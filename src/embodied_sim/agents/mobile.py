"""Agents for the MuJoCo 3-D lab.

Every agent maps a :class:`LabObservation` to a :class:`WheelCommand` through three explicit
stages, so perception, decision-making and actuation stay separate:

1. ``perceive(observation) -> Percept``  — interpret sensors (and update memory, if any);
2. ``decide(percept) -> VelocityCommand`` — choose a body velocity;
3. actuation — :func:`velocity_to_wheel_command` turns it into wheel targets.

Agents never touch the simulator: the environment applies the wheel command to the motors.
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from embodied_sim.agents.mapping import OccupancyGrid, astar, dilate
from embodied_sim.robots.interfaces import (
    DriveGeometry,
    LabObservation,
    Pose2D,
    RangeScan,
    VelocityCommand,
    WheelCommand,
    wrap_angle,
)
from embodied_sim.robots.kinematics import velocity_to_wheel_command

Point = tuple[float, float]

REAR_CLEARANCE = 0.45  # [m] free space needed behind the robot to back up


@dataclass(frozen=True, slots=True)
class AgentStatus:
    """What an agent reports about itself for monitoring (never fed back into the sim)."""

    mode: str
    command: VelocityCommand
    path: tuple[Point, ...] = ()
    path_version: int = 0
    map_cells: tuple[Point, ...] = ()
    map_version: int = 0
    details: dict[str, float | str] = field(default_factory=dict)


class MobileAgent(Protocol):
    name: str

    def reset(self, seed: int | None = None) -> None:
        """Prepare for a new episode (reseed randomness, clear memory)."""

    def act(self, observation: LabObservation) -> WheelCommand:
        """Choose the next wheel command."""

    def status(self) -> AgentStatus:
        """Report the current internal state for telemetry."""


@dataclass(frozen=True, slots=True)
class Percept:
    """Interpreted observation shared by the built-in agents."""

    time: float
    pose: Pose2D
    scan: RangeScan
    goal: Point
    goal_distance: float
    goal_bearing: float
    front_clearance: float
    in_collision: bool
    drive: DriveGeometry


class ModularAgent(ABC):
    """Template for perceive → decide → actuate agents."""

    name: str

    def __init__(self) -> None:
        self._command = VelocityCommand(0.0, 0.0)
        self._mode = "idle"

    def reset(self, seed: int | None = None) -> None:  # noqa: ARG002 - overridden
        self._command = VelocityCommand(0.0, 0.0)
        self._mode = "idle"

    def perceive(self, observation: LabObservation) -> Percept:
        o = observation
        gx, gy = o.goal
        return Percept(
            time=o.time,
            pose=o.pose,
            scan=o.scan,
            goal=o.goal,
            goal_distance=o.pose.distance_to(gx, gy),
            goal_bearing=o.pose.bearing_to(gx, gy),
            front_clearance=o.scan.min_in_sector(0.0, math.radians(35)),
            in_collision=o.in_collision,
            drive=o.drive,
        )

    @abstractmethod
    def decide(self, percept: Percept) -> VelocityCommand:
        """Choose a body velocity from the percept (the decision stage)."""

    def act(self, observation: LabObservation) -> WheelCommand:
        percept = self.perceive(observation)
        self._command = self.decide(percept)
        return velocity_to_wheel_command(self._command, observation.drive)

    def status(self) -> AgentStatus:
        return AgentStatus(mode=self._mode, command=self._command)


# --------------------------------------------------------------------------- random


class RandomAgent(ModularAgent):
    """Drives random (v, omega) segments of random duration. A lower bound for comparison."""

    name = "random"

    def __init__(self) -> None:
        super().__init__()
        self._rng = random.Random()  # noqa: S311 - simulation, not cryptography
        self._until = 0.0

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._rng = random.Random(seed)  # noqa: S311
        self._until = 0.0

    def decide(self, percept: Percept) -> VelocityCommand:
        if percept.time >= self._until:
            top = percept.drive.max_linear_speed
            self._until = percept.time + self._rng.uniform(0.5, 2.5)
            self._command = VelocityCommand(
                v=self._rng.uniform(-0.2, 0.7) * top, omega=self._rng.uniform(-1.5, 1.5)
            )
            self._mode = "wander"
        return self._command


# ------------------------------------------------------------------------- reactive


class _StuckDetector:
    """Flags lack of progress: less than ``min_motion`` metres moved within ``window`` s."""

    def __init__(self, window: float = 4.0, min_motion: float = 0.3) -> None:
        self.window, self.min_motion = window, min_motion
        self._anchor: tuple[float, Point] | None = None

    def reset(self) -> None:
        self._anchor = None

    def update(self, time: float, pose: Pose2D) -> bool:
        if (
            self._anchor is None
            or math.hypot(pose.x - self._anchor[1][0], pose.y - self._anchor[1][1])
            >= self.min_motion
        ):
            self._anchor = (time, (pose.x, pose.y))
            return False
        if time - self._anchor[0] >= self.window:
            self._anchor = (time, (pose.x, pose.y))
            return True
        return False


class ReactiveNavigationAgent(ModularAgent):
    """Goal-seeking obstacle avoidance from the current scan only (no memory).

    Scores candidate headings by alignment with the goal, rejects headings without enough
    clearance, and scales speed with free space ahead. A stuck detector triggers a short
    back-up-and-turn escape. Like any memoryless controller it can be trapped by concave
    obstacles (e.g. a closed room whose door is on the far side).
    """

    name = "reactive"
    SAFE_CLEARANCE = 0.55
    STOP_DISTANCE = 0.32
    SLOW_DISTANCE = 1.2

    def __init__(self) -> None:
        super().__init__()
        self._rng = random.Random()  # noqa: S311
        self._stuck = _StuckDetector()
        self._escape_until = 0.0
        self._escape_turn = 1.0
        self._backup_until = 0.0

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self._rng = random.Random(seed)  # noqa: S311
        self._stuck.reset()
        self._escape_until = self._backup_until = 0.0

    def decide(self, percept: Percept) -> VelocityCommand:
        p = percept
        top = 0.8 * p.drive.max_linear_speed
        if self._stuck.update(p.time, p.pose) or (p.in_collision and self._escape_until <= p.time):
            self._backup_until = p.time + 0.8
            self._escape_until = p.time + 2.0 + self._rng.uniform(0.0, 1.5)
            left = p.scan.min_in_sector(math.pi / 2, math.radians(50))
            right = p.scan.min_in_sector(-math.pi / 2, math.radians(50))
            self._escape_turn = 1.0 if left >= right else -1.0
        if p.time < self._backup_until:
            self._mode = "escape"
            rear = p.scan.min_in_sector(math.pi, math.radians(40))
            return VelocityCommand(-0.15 if rear > REAR_CLEARANCE else 0.0, 0.6 * self._escape_turn)
        if p.time < self._escape_until:
            self._mode = "escape"
            if p.front_clearance > 1.0:
                return VelocityCommand(0.5 * top, 0.3 * self._escape_turn)
            return VelocityCommand(0.0, 1.2 * self._escape_turn)
        return self.steer(p, p.goal_bearing, top, mode="seek_goal")

    def steer(self, p: Percept, desired: float, top: float, *, mode: str) -> VelocityCommand:
        """Head towards ``desired`` (robot-frame bearing) while avoiding obstacles."""
        best, best_score = None, -math.inf
        sector = math.radians(28)
        for k in range(-12, 12):
            heading = k * math.radians(15)
            clear = p.scan.min_in_sector(heading, sector)
            if clear < self.SAFE_CLEARANCE:
                continue
            score = (
                math.cos(wrap_angle(heading - desired))
                - 0.1 * abs(heading) / math.pi
                + 0.15 * min(clear, 3.0) / 3.0
            )
            if score > best_score:
                best, best_score = heading, score
        # Heading straight at a nearby goal is fine even if clearance is small.
        if p.goal_distance < 1.0 and abs(p.goal_bearing) < math.radians(30):
            best = p.goal_bearing
        if best is None:
            self._mode = "blocked"
            left = p.scan.min_in_sector(math.pi / 2, math.radians(60))
            right = p.scan.min_in_sector(-math.pi / 2, math.radians(60))
            return VelocityCommand(0.0, 1.2 if left >= right else -1.2)
        self._mode = mode
        omega = max(-1.8, min(1.8, 2.2 * best))
        if abs(best) > math.radians(70):
            return VelocityCommand(0.0, omega)
        span = self.SLOW_DISTANCE - self.STOP_DISTANCE
        front = max(0.0, min(1.0, (p.front_clearance - self.STOP_DISTANCE) / span))
        if p.goal_distance < 1.0:
            front = max(front, 0.5)
        v = top * front * max(0.0, math.cos(best))
        v = min(v, max(0.15, p.goal_distance))
        return VelocityCommand(v, omega)


# ------------------------------------------------------------------------- explorer


class MemoryExplorerAgent(ReactiveNavigationAgent):
    """Builds an occupancy map from its scans and plans on it with A*.

    Unknown space is assumed free (optimistic planning), as in the GridWorld ``ExplorerAgent``:
    the robot heads for the goal and the map corrects wrong assumptions as walls are seen. The
    path is followed with pure pursuit; the reactive layer handles close obstacles and escapes.
    When no path exists on the map (e.g. a closed door was mapped as wall) evidence of
    occupancy is decayed and the agent replans.
    """

    name = "explorer"
    RESOLUTION = 0.2
    INFLATE = 0.4  # [m], robot half-diagonal plus margin
    REPLAN_PERIOD = 1.0  # [s]
    LOOKAHEAD = 0.8  # [m]
    MAP_PUBLISH_PERIOD = 1.0  # [s]

    def __init__(self) -> None:
        super().__init__()
        self.map = OccupancyGrid(resolution=self.RESOLUTION)
        self._path: list[Point] = []
        self._path_version = 0
        self._last_plan = -math.inf
        self._map_cells: tuple[Point, ...] = ()
        self._map_version = 0
        self._last_map_publish = -math.inf

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
        self.map = OccupancyGrid(resolution=self.RESOLUTION)
        self._path = []
        self._path_version = 0
        self._last_plan = -math.inf
        self._map_cells = ()
        self._map_version = 0
        self._last_map_publish = -math.inf

    def perceive(self, observation: LabObservation) -> Percept:
        percept = super().perceive(observation)
        self.map.integrate(percept.pose, percept.scan)
        if percept.time - self._last_map_publish >= self.MAP_PUBLISH_PERIOD:
            self._map_cells = tuple(self.map.occupied_cells_world())
            self._map_version += 1
            self._last_map_publish = percept.time
        return percept

    def _plan(self, p: Percept) -> bool:
        occupied = self.map.occupied()
        radius = math.ceil(self.INFLATE / self.RESOLUTION)
        blocked = dilate(occupied, radius)
        near = dilate(occupied, radius + 2) & ~blocked
        cost = np.where(near, 2.0, 0.0)
        start = self.map.to_cell(p.pose.x, p.pose.y)
        goal = self.map.to_cell(*p.goal)
        blocked[goal] = False
        cells = astar(blocked, start, goal, cost=cost)
        if cells is None:
            self.map.forget()
            return False
        self._path = [self.map.to_world(c) for c in cells[1:]] + [p.goal]
        self._path_version += 1
        return True

    def _path_blocked(self) -> bool:
        occupied = self.map.occupied()
        for x, y in self._path[:15]:
            c = self.map.to_cell(x, y)
            if self.map.inside(c) and occupied[c]:
                return True
        return False

    def _lookahead(self, pose: Pose2D) -> Point:
        if not self._path:
            return (pose.x, pose.y)
        nearest = min(
            range(len(self._path)),
            key=lambda i: math.hypot(self._path[i][0] - pose.x, self._path[i][1] - pose.y),
        )
        del self._path[:nearest]
        for x, y in self._path:
            if math.hypot(x - pose.x, y - pose.y) >= self.LOOKAHEAD:
                return (x, y)
        return self._path[-1]

    def _off_path(self, pose: Pose2D) -> bool:
        if not self._path:
            return True
        return min(math.hypot(x - pose.x, y - pose.y) for x, y in self._path) > 1.0

    def decide(self, percept: Percept) -> VelocityCommand:
        p = percept
        top = 0.8 * p.drive.max_linear_speed
        stuck = self._stuck.update(p.time, p.pose)
        if stuck or (p.in_collision and self._escape_until <= p.time):
            self._backup_until = p.time + 0.8
            self._escape_until = p.time + 1.2
            left = p.scan.min_in_sector(math.pi / 2, math.radians(50))
            right = p.scan.min_in_sector(-math.pi / 2, math.radians(50))
            self._escape_turn = 1.0 if left >= right else -1.0
            self._last_plan = -math.inf
            if stuck:
                self.map.forget(0.7)
        if p.time < self._backup_until:
            self._mode = "escape"
            rear = p.scan.min_in_sector(math.pi, math.radians(40))
            return VelocityCommand(-0.15 if rear > REAR_CLEARANCE else 0.0, 0.5 * self._escape_turn)

        due = p.time - self._last_plan >= self.REPLAN_PERIOD
        if due or self._path_blocked() or self._off_path(p.pose):
            self._last_plan = p.time
            if not self._plan(p) and not self._plan(p):
                self._path = []
        if not self._path:
            return self.steer(p, p.goal_bearing, top, mode="fallback")

        tx, ty = self._lookahead(p.pose)
        bearing = p.pose.bearing_to(tx, ty)
        if p.front_clearance < self.STOP_DISTANCE and abs(bearing) < math.radians(40):
            return self.steer(p, bearing, top, mode="avoid")
        self._mode = "follow_path"
        omega = max(-1.8, min(1.8, 2.5 * bearing))
        if abs(bearing) > math.radians(55):
            return VelocityCommand(0.0, omega)
        span = self.SLOW_DISTANCE - self.STOP_DISTANCE
        front = max(0.25, min(1.0, (p.front_clearance - self.STOP_DISTANCE) / span))
        v = top * front * math.cos(bearing)
        v = min(v, max(0.15, p.goal_distance))
        return VelocityCommand(v, omega)

    def status(self) -> AgentStatus:
        path = tuple(self._path[::2]) + ((self._path[-1],) if self._path else ())
        return AgentStatus(
            mode=self._mode,
            command=self._command,
            path=path,
            path_version=self._path_version,
            map_cells=self._map_cells,
            map_version=self._map_version,
            details={"map_known": round(self.map.known_fraction(), 3)},
        )


MOBILE_AGENTS: dict[str, type[ModularAgent]] = {
    "random": RandomAgent,
    "reactive": ReactiveNavigationAgent,
    "explorer": MemoryExplorerAgent,
}

AGENT_DESCRIPTIONS: dict[str, str] = {
    "random": "Random velocity segments; lower-bound baseline",
    "reactive": "Memoryless goal seeking with range-based obstacle avoidance",
    "explorer": "Occupancy-grid memory + A* planning + pure-pursuit tracking",
}
