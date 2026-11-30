"""Simulation session: owns the environment, the agent and the simulation lifecycle.

The session runs independently of any client. Two asyncio tasks drive it:

* ``run``    — paces physics against wall-clock time times ``speed``. Control steps run in
  a worker thread (``asyncio.to_thread``) so the event loop stays responsive.
* ``stream`` — at ``stream_hz`` snapshots the state once and offers it to every subscriber.
  Slow clients drop state frames (never events), so one bad connection cannot stall the sim.

A ``threading.Lock`` serialises stepping, commands and snapshots.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import threading
import time
from collections import deque
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from embodied_sim.agents.mobile import AGENT_DESCRIPTIONS, MOBILE_AGENTS, AgentStatus, MobileAgent
from embodied_sim.api.schemas import (
    AgentTelemetry,
    CatalogEntry,
    CollisionTelemetry,
    Command,
    DoorTelemetry,
    EpisodeEndMessage,
    EpisodeSummary,
    EpisodeTelemetry,
    HelloMessage,
    ManualDriveCommand,
    Mode,
    PauseCommand,
    ResetCommand,
    RobotTelemetry,
    SceneMessage,
    SetAgentCommand,
    SetAutoResetCommand,
    SetEnvironmentCommand,
    SetModeCommand,
    SetSpeedCommand,
    Settings,
    SettingsMessage,
    StartCommand,
    StateMessage,
    StepCommand,
)
from embodied_sim.environments.mujoco3d.config import ENVIRONMENTS, LabConfig
from embodied_sim.environments.mujoco3d.env import LabEnvironment
from embodied_sim.robots.interfaces import LabObservation, VelocityCommand, WheelCommand
from embodied_sim.robots.kinematics import velocity_to_wheel_command, wheels_to_unicycle
from embodied_sim.visualization.scene import describe_scene

logger = logging.getLogger(__name__)

MANUAL_TIMEOUT = 0.5  # [s] tele-operation dead-man: stop if no command arrives in time
MAX_CATCH_UP = 0.25  # [s of wall time] simulated per pacing tick at most
HISTORY = 50


class SessionError(ValueError):
    """A command could not be applied (unknown agent, environment, ...)."""


class SessionConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    environment: str = "facility"
    agent: str = "explorer"
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    speed: float = Field(default=1.0, ge=0.1, le=20.0)
    stream_hz: float = Field(default=30.0, ge=1.0, le=120.0)
    mode: Mode = "autonomous"
    auto_reset: bool = True
    autostart: bool = True
    timestep: float = Field(default=0.002, ge=1e-4, le=0.01)
    control_hz: float = Field(default=20.0, ge=1.0, le=500.0)
    robot_mass: float = Field(default=4.0, gt=0.2, le=50.0)
    max_episode_time: float = Field(default=120.0, gt=0.0, le=3600.0)

    @field_validator("agent")
    @classmethod
    def _known_agent(cls, v: str) -> str:
        if v not in MOBILE_AGENTS:
            raise ValueError(f"unknown agent {v!r}; choose from {sorted(MOBILE_AGENTS)}")
        return v

    def lab_config(self, environment: str | None = None) -> LabConfig:
        return LabConfig(
            environment=environment or self.environment,
            timestep=self.timestep,
            control_hz=self.control_hz,
            robot_mass=self.robot_mass,
            max_episode_time=self.max_episode_time,
        )


class Subscriber:
    """One connected client: a bounded outbox plus the map/path versions it has seen."""

    def __init__(self, maxsize: int = 16) -> None:
        self.queue: asyncio.Queue[str] = asyncio.Queue(maxsize=maxsize)
        self.path_key: tuple[int, int] = (-1, -1)  # (episode id, path version) last sent
        self.map_key: tuple[int, int] = (-1, -1)
        self.dropped = 0

    def offer_state(self, text: str) -> bool:
        if self.queue.full():
            self.dropped += 1
            return False
        self.queue.put_nowait(text)
        return True

    def offer_event(self, text: str) -> None:
        while self.queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()
        self.queue.put_nowait(text)


def _r(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


class SimulationSession:
    def __init__(self, config: SessionConfig | None = None) -> None:
        self.config = config or SessionConfig()
        cfg = self.config
        self._lock = threading.Lock()
        self.env = LabEnvironment(cfg.lab_config())
        self.agent_name = cfg.agent
        self.agent: MobileAgent = MOBILE_AGENTS[cfg.agent]()
        self.mode: Mode = cfg.mode
        self.speed = cfg.speed
        self.auto_reset = cfg.auto_reset
        self.running = cfg.autostart
        self.seed = cfg.seed
        self.episode_id = 0
        self.history: deque[EpisodeSummary] = deque(maxlen=HISTORY)
        self.subscribers: set[Subscriber] = set()
        self._manual = (0.0, 0.0, -math.inf)
        self._seq = 0
        self._pending_events: list[BaseModel] = []
        self._rtf_window: deque[tuple[float, float]] = deque(maxlen=120)
        self._stopped = asyncio.Event()
        self._obs = self._reset_locked(self.seed)

    # ------------------------------------------------------------------ catalogue
    @staticmethod
    def catalog() -> tuple[list[CatalogEntry], list[CatalogEntry]]:
        agents = [CatalogEntry(name=n, description=AGENT_DESCRIPTIONS[n]) for n in MOBILE_AGENTS]
        envs = [CatalogEntry(name=n, description=d) for n, (_, d) in ENVIRONMENTS.items()]
        return agents, envs

    def settings(self) -> Settings:
        return Settings(
            running=self.running,
            speed=self.speed,
            mode=self.mode,
            agent=self.agent_name,
            environment=self.env.config.environment,
            seed=self.seed,
            auto_reset=self.auto_reset,
            stream_hz=self.config.stream_hz,
            control_hz=self.env.config.control_hz,
            timestep=self.env.config.timestep,
        )

    def hello(self) -> HelloMessage:
        agents, envs = self.catalog()
        with self._lock:
            return HelloMessage(agents=agents, environments=envs, settings=self.settings())

    def scene_message(self) -> SceneMessage:
        with self._lock:
            return SceneMessage(scene=describe_scene(self.env))

    # ---------------------------------------------------------------- commands
    def handle(self, command: Command) -> None:
        """Apply a validated client command. Raises SessionError for invalid requests."""
        with self._lock:
            self._handle_locked(command)
            self._pending_events.append(SettingsMessage(settings=self.settings()))

    def _handle_locked(self, command: Command) -> None:  # noqa: PLR0912 - flat dispatch
        match command:
            case StartCommand():
                if not self.env.active:
                    self._obs = self._reset_locked(self.seed)
                self.running = True
            case PauseCommand():
                self.running = False
            case StepCommand():
                self.running = False
                self._advance_locked(1)
            case ResetCommand(seed=seed):
                self._obs = self._reset_locked(self.seed if seed is None else seed)
            case SetSpeedCommand(speed=speed):
                self.speed = speed
            case SetModeCommand(mode=mode):
                self.mode = mode
                self._manual = (0.0, 0.0, -math.inf)
            case SetAgentCommand(agent=name):
                if name not in MOBILE_AGENTS:
                    raise SessionError(f"unknown agent {name!r}")
                self.agent_name = name
                self.agent = MOBILE_AGENTS[name]()
                self._obs = self._reset_locked(self.seed)
            case SetEnvironmentCommand(environment=name):
                if name not in ENVIRONMENTS:
                    raise SessionError(f"unknown environment {name!r}")
                self.env = LabEnvironment(self.config.lab_config(name))
                self._obs = self._reset_locked(self.seed)
                self._pending_events.append(SceneMessage(scene=describe_scene(self.env)))
            case SetAutoResetCommand(enabled=enabled):
                self.auto_reset = enabled
            case ManualDriveCommand(linear=linear, angular=angular):
                self._manual = (linear, angular, time.monotonic())
        logger.info("command", extra={"command": command.type, "episode": self.episode_id})

    # ------------------------------------------------------------------ stepping
    def _reset_locked(self, seed: int) -> LabObservation:
        self.seed = seed
        self.episode_id += 1
        self.agent.reset(seed=seed)
        obs = self.env.reset(seed=seed)
        logger.info(
            "episode start",
            extra={
                "episode": self.episode_id,
                "seed": seed,
                "agent": self.agent_name,
                "environment": self.env.config.environment,
                "goal": self.env.goal.name,
            },
        )
        return obs

    def _manual_command(self) -> WheelCommand:
        linear, angular, stamp = self._manual
        if time.monotonic() - stamp > MANUAL_TIMEOUT:
            return WheelCommand(0.0, 0.0)
        drive = self._obs.drive
        cmd = VelocityCommand(linear * drive.max_linear_speed, angular * 2.0)
        return velocity_to_wheel_command(cmd, drive)

    def advance(self, n: int) -> None:
        """Run ``n`` control steps (thread-safe)."""
        with self._lock:
            self._advance_locked(n)

    def _advance_locked(self, n: int) -> None:
        for _ in range(n):
            if not self.env.active:
                return
            if self.mode == "autonomous":
                command = self.agent.act(self._obs)
            else:
                command = self._manual_command()
            result = self.env.step(command)
            self._obs = result.observation
            if result.done:
                self._finish_episode()
                if not (self.auto_reset and self.mode == "autonomous"):
                    self.running = False
                    return
                self._obs = self._reset_locked(self.seed + 1)

    def _finish_episode(self) -> None:
        s = self.env.stats
        efficiency = (
            min(1.0, s.initial_goal_distance / max(s.distance_travelled, 1e-9))
            if s.status == "success"
            else None
        )
        summary = EpisodeSummary(
            id=self.episode_id,
            seed=self.seed,
            agent=self.agent_name if self.mode == "autonomous" else "manual",
            environment=self.env.config.environment,
            mode=self.mode,
            status=s.status,
            time=_r(s.sim_time, 3),
            steps=s.steps,
            reward=_r(s.total_reward, 3),
            distance_travelled=_r(s.distance_travelled, 3),
            collisions=s.collisions,
            path_efficiency=None if efficiency is None else _r(efficiency, 3),
        )
        self.history.append(summary)
        self._pending_events.append(EpisodeEndMessage(summary=summary, history=list(self.history)))
        logger.info("episode end", extra=summary.model_dump())

    # ------------------------------------------------------------------ snapshot
    def snapshot(self) -> StateMessage:
        with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> StateMessage:
        env = self.env
        d = env.engine.data
        bodies: list[float] = []
        for b in range(1, env.engine.model.nbody):
            bodies.extend(_r(v) for v in d.xpos[b])
            bodies.extend(_r(v, 5) for v in d.xquat[b])
        rs = env.robot_state()
        status = self.agent.status()
        s = env.stats
        cmd = env.last_command
        if self.mode == "manual":
            g = env.robot.geometry
            v, omega = wheels_to_unicycle(
                cmd.left * g.max_wheel_speed,
                cmd.right * g.max_wheel_speed,
                g.wheel_radius,
                g.wheel_separation,
            )
            status = AgentStatus(mode="teleop", command=VelocityCommand(v, omega))
        self._seq += 1
        return StateMessage(
            seq=self._seq,
            sim_time=_r(env.engine.time, 3),
            real_time_factor=_r(self._real_time_factor(), 2),
            running=self.running,
            bodies=bodies,
            robot=RobotTelemetry(
                x=_r(rs.pose.x),
                y=_r(rs.pose.y),
                z=_r(rs.height),
                yaw=_r(rs.pose.yaw),
                tilt=_r(rs.tilt),
                speed=_r(rs.forward_speed),
                yaw_rate=_r(rs.yaw_rate),
                wheel_speed=[_r(v, 3) for v in rs.wheel_speeds],
                wheel_target=[_r(v, 3) for v in rs.wheel_targets],
                wheel_torque=[_r(v, 4) for v in rs.wheel_torques],
                encoders=[_r(v, 3) for v in rs.encoders],
                gyro=[_r(v, 3) for v in rs.gyro],
                accel=[_r(v, 3) for v in rs.accelerometer],
                command=[_r(cmd.left, 3), _r(cmd.right, 3)],
            ),
            ranges=[_r(v, 3) for v in self._obs.scan.ranges],
            collision=CollisionTelemetry(
                in_contact=env.collisions.in_contact,
                count=env.collisions.count,
                last=env.collisions.last_contact,
            ),
            agent=AgentTelemetry(
                name=self.agent_name if self.mode == "autonomous" else "manual",
                mode=status.mode,
                v=_r(status.command.v, 3),
                omega=_r(status.command.omega, 3),
                path_version=status.path_version,
                path=[[_r(x, 2), _r(y, 2)] for x, y in status.path],
                map_version=status.map_version,
                map=[[_r(x, 2), _r(y, 2)] for x, y in status.map_cells],
                details=status.details,
            ),
            episode=EpisodeTelemetry(
                id=self.episode_id,
                seed=self.seed,
                step=s.steps,
                time=_r(s.sim_time, 3),
                reward=_r(s.total_reward, 3),
                goal=env.goal.name,
                goal_x=env.goal.x,
                goal_y=env.goal.y,
                goal_radius=env.goal.radius,
                goal_distance=_r(s.goal_distance, 3),
                initial_goal_distance=_r(s.initial_goal_distance, 3),
                distance_travelled=_r(s.distance_travelled, 3),
                collisions=s.collisions,
                status=s.status,
            ),
            doors=[
                DoorTelemetry(name=ds.name, opening=_r(ds.opening, 3), open=ds.commanded_open)
                for ds in env.door_states()
            ],
        )

    def _real_time_factor(self) -> float:
        w = self._rtf_window
        if len(w) < 2 or w[-1][0] - w[0][0] <= 0:  # noqa: PLR2004 - need two samples
            return 0.0
        return max(0.0, (w[-1][1] - w[0][1]) / (w[-1][0] - w[0][0]))

    def drain_events(self) -> list[BaseModel]:
        with self._lock:
            events, self._pending_events = self._pending_events, []
        return events

    # ------------------------------------------------------------------ async loops
    def stop(self) -> None:
        self._stopped.set()

    async def run(self, tick: float = 1 / 120) -> None:
        """Pace the simulation against wall-clock time until :meth:`stop`."""
        last = time.monotonic()
        debt = 0.0
        while not self._stopped.is_set():
            now = time.monotonic()
            elapsed, last = now - last, now
            dt = self.env.config.control_dt
            if self.running:
                debt = min(debt + min(elapsed, MAX_CATCH_UP) * self.speed, MAX_CATCH_UP * 20)
                n = int(debt / dt)
                if n:
                    debt -= n * dt
                    await asyncio.to_thread(self.advance, n)
            else:
                debt = 0.0
            sim_time = self.env.engine.time
            if self._rtf_window and sim_time < self._rtf_window[-1][1]:
                self._rtf_window.clear()  # a new episode started
            self._rtf_window.append((now, sim_time))
            await asyncio.sleep(tick)

    async def stream(self) -> None:
        """Broadcast events immediately and state frames at ``stream_hz``."""
        period = 1.0 / self.config.stream_hz
        while not self._stopped.is_set():
            started = time.monotonic()
            self.broadcast_pending()
            if self.subscribers:
                state = self.snapshot()
                self.publish_state(state)
            await asyncio.sleep(max(0.0, period - (time.monotonic() - started)))

    def broadcast_pending(self) -> None:
        for event in self.drain_events():
            text = event.model_dump_json()
            for sub in list(self.subscribers):
                sub.offer_event(text)

    def publish_state(self, state: StateMessage) -> None:
        base = state.model_dump(mode="json")
        agent = base["agent"]
        path, cells = agent.pop("path"), agent.pop("map")
        path_key = (state.episode.id, state.agent.path_version)
        map_key = (state.episode.id, state.agent.map_version)
        for sub in list(self.subscribers):
            message: dict[str, Any] = {**base, "agent": dict(agent)}
            message["agent"]["path"] = path if sub.path_key != path_key else None
            message["agent"]["map"] = cells if sub.map_key != map_key else None
            if sub.offer_state(json.dumps(message, separators=(",", ":"))):
                sub.path_key, sub.map_key = path_key, map_key
