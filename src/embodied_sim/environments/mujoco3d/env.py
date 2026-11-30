"""The 3-D lab environment: MuJoCo physics behind the package's reset/step contract.

Step semantics mirror :mod:`embodied_sim.core`: ``terminated`` when the robot's centre is inside
the goal zone, ``truncated`` when simulated time reaches ``max_episode_time``. One ``step`` is
one control period: the wheel command is applied to the actuators and physics advances
``config.substeps`` steps of ``config.timestep``.

Determinism: ``reset(seed)`` derives every random choice (spawn, goal, object jitter, sensor
noise) from ``seed`` with NumPy generators owned by this instance, and MuJoCo itself is
deterministic, so the same seed and the same commands reproduce an episode exactly.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from embodied_sim.environments.mujoco3d.config import ENVIRONMENTS, ROBOTS, LabConfig
from embodied_sim.environments.mujoco3d.doors import DoorController, DoorState
from embodied_sim.errors import EpisodeOverError
from embodied_sim.physics.engine import PhysicsEngine
from embodied_sim.physics.mjcf import ModelError, model_path
from embodied_sim.robots.diffdrive import DifferentialDriveRobot, RobotState, quaternion_from_yaw
from embodied_sim.robots.interfaces import LabObservation, Pose2D, WheelCommand
from embodied_sim.sensors.collision import CollisionMonitor
from embodied_sim.sensors.range import RangeSensorArray

logger = logging.getLogger(__name__)

SETTLE_STEPS = 100  # physics steps with zero command after reset, so contacts are resting
SPAWN_JITTER = 0.3  # [m]
OBJECT_JITTER = 0.25  # [m]


@dataclass(frozen=True, slots=True)
class TargetZone:
    name: str
    x: float
    y: float
    radius: float


@dataclass(slots=True)
class EpisodeStats:
    seed: int | None = None
    steps: int = 0
    sim_time: float = 0.0
    total_reward: float = 0.0
    distance_travelled: float = 0.0
    collisions: int = 0
    initial_goal_distance: float = 0.0
    goal_distance: float = 0.0
    status: str = "running"  # running | success | timeout


@dataclass(frozen=True, slots=True)
class LabStepResult:
    observation: LabObservation
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class LabEnvironment:
    """A differential-drive robot in a MuJoCo scene, driven only through its wheel actuators."""

    def __init__(self, config: LabConfig | None = None) -> None:
        self.config = config or LabConfig()
        env_file = ENVIRONMENTS[self.config.environment][0]
        self.engine = PhysicsEngine.from_files(
            model_path("environments", env_file),
            model_path("robots", ROBOTS[self.config.robot]),
            chassis_mass=self.config.robot_mass,
            timestep=self.config.timestep,
        )
        self.robot = DifferentialDriveRobot(self.engine)
        self.ranges = RangeSensorArray(
            self.engine, max_range=self.config.sensor_range, noise_std=self.config.range_noise_std
        )
        floor = [self.engine.geom_id("floor")]
        self.collisions = CollisionMonitor(self.engine, self.robot.body_ids, floor)
        self.doors = DoorController(self.engine, self.config.door_trigger_radius)
        self.targets = self._discover_targets()
        self.spawns = self._discover_spawns()
        self._movables = self._discover_movables()
        self._initial_qpos = np.array(self.engine.data.qpos, copy=True)
        self.goal = self.targets[0]
        self.stats = EpisodeStats()
        self._last_command = WheelCommand(0.0, 0.0)
        self._active = False
        self._rng = np.random.default_rng()

    # --------------------------------------------------------------- discovery
    def _discover_targets(self) -> list[TargetZone]:
        m = self.engine.model
        zones = []
        for gid, name in enumerate(self.engine.names("geom")):
            if name.startswith("target_"):
                x, y = (float(v) for v in m.geom_pos[gid][:2])
                zones.append(TargetZone(name, x, y, float(m.geom_size[gid][0])))
        if not zones:
            raise ModelError("environment defines no target_* zones")
        return zones

    def _discover_spawns(self) -> list[tuple[str, float, float]]:
        m = self.engine.model
        spawns = [
            (name, float(m.site_pos[sid][0]), float(m.site_pos[sid][1]))
            for sid, name in enumerate(self.engine.names("site"))
            if name.startswith("spawn_")
        ]
        if not spawns:
            raise ModelError("environment defines no spawn_* sites")
        return spawns

    def _discover_movables(self) -> list[tuple[int, int]]:
        found = []
        for bid, name in enumerate(self.engine.names("body")):
            if name.startswith("movable_"):
                joint = self.engine.free_joint_of(bid)
                if joint is None:
                    raise ModelError(f"movable body {name!r} needs a free joint")
                found.append((bid, joint))
        return found

    # ------------------------------------------------------------------ episode
    def reset(self, seed: int | None = None) -> LabObservation:
        rng = np.random.default_rng(seed)
        self._rng = np.random.default_rng(None if seed is None else seed + 1_000_003)
        self.engine.reset()
        self.ranges.reset(None if seed is None else seed + 2_000_003)
        self.doors.reset()

        spawn_index = int(rng.integers(len(self.spawns)))
        _, sx, sy = self.spawns[spawn_index]
        sx += float(rng.uniform(-SPAWN_JITTER, SPAWN_JITTER))
        sy += float(rng.uniform(-SPAWN_JITTER, SPAWN_JITTER))
        yaw = float(rng.uniform(-math.pi, math.pi))
        far = [
            t
            for t in self.targets
            if math.hypot(t.x - sx, t.y - sy) >= self.config.min_goal_distance
        ]
        candidates = far or self.targets
        self.goal = candidates[int(rng.integers(len(candidates)))]

        for body, joint in self._movables:
            q = int(self.engine.model.jnt_qposadr[joint])
            home = self._initial_qpos[q : q + 3].copy()
            home[:2] += rng.uniform(-OBJECT_JITTER, OBJECT_JITTER, size=2)
            angle = float(rng.uniform(-math.pi, math.pi))
            self.engine.set_free_joint(joint, home, quaternion_from_yaw(angle))
            del body

        self.robot.place(sx, sy, yaw)
        self.robot.apply(WheelCommand(0.0, 0.0))
        self.engine.forward()
        self.engine.step(SETTLE_STEPS)
        self.engine.data.time = 0.0
        self.collisions.reset()
        self._last_command = WheelCommand(0.0, 0.0)

        pose = self.robot.pose()
        distance = pose.distance_to(self.goal.x, self.goal.y)
        self.stats = EpisodeStats(seed=seed, initial_goal_distance=distance, goal_distance=distance)
        self._active = True
        logger.debug(
            "episode reset",
            extra={"seed": seed, "goal": self.goal.name, "spawn": self.spawns[spawn_index][0]},
        )
        return self._observe()

    def step(self, command: WheelCommand) -> LabStepResult:
        if not self._active:
            raise EpisodeOverError("episode is over; call reset()")
        cmd = command.clipped()
        self._last_command = cmd
        cfg = self.config
        before = self.robot.pose()
        prev_distance = self.stats.goal_distance

        self.robot.apply(cmd)
        self.doors.update(before.x, before.y)
        for _ in range(cfg.substeps):
            self.engine.step()
            self.collisions.sample()
        new_collision = self.collisions.commit()

        after = self.robot.pose()
        distance = after.distance_to(self.goal.x, self.goal.y)
        terminated = distance <= self.goal.radius
        truncated = not terminated and self.engine.time >= cfg.max_episode_time - 1e-9

        reward = (prev_distance - distance) - cfg.time_penalty
        if new_collision:
            reward -= cfg.collision_penalty
        if terminated:
            reward += cfg.goal_reward

        s = self.stats
        s.steps += 1
        s.sim_time = self.engine.time
        s.total_reward += reward
        s.distance_travelled += math.hypot(after.x - before.x, after.y - before.y)
        s.collisions = self.collisions.count
        s.goal_distance = distance
        if terminated or truncated:
            s.status = "success" if terminated else "timeout"
            self._active = False
            self.robot.apply(WheelCommand(0.0, 0.0))

        info = {
            "collision": new_collision,
            "collisions": self.collisions.count,
            "goal_distance": distance,
            "status": s.status,
        }
        return LabStepResult(self._observe(), reward, terminated, truncated, info)

    @property
    def active(self) -> bool:
        return self._active

    @property
    def last_command(self) -> WheelCommand:
        return self._last_command

    # -------------------------------------------------------------- observation
    def _observe(self) -> LabObservation:
        state = self.robot.state()
        pose = state.pose
        sigma = self.config.pose_noise_std
        if sigma > 0:
            dx, dy = self._rng.normal(0.0, sigma, size=2)
            pose = Pose2D(pose.x + float(dx), pose.y + float(dy), pose.yaw)
        return LabObservation(
            time=self.engine.time,
            step=self.stats.steps,
            pose=pose,
            velocity=state.odometry,
            scan=self.ranges.read(),
            goal=(self.goal.x, self.goal.y),
            goal_radius=self.goal.radius,
            drive=self.robot.geometry,
            in_collision=self.collisions.in_contact,
        )

    def robot_state(self) -> RobotState:
        return self.robot.state()

    def door_states(self) -> list[DoorState]:
        return self.doors.states()
