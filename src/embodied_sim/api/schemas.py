"""WebSocket message schema (Pydantic-validated, mirrored in ``web/src/types/messages.ts``).

Client → server: one JSON object per message, discriminated by ``type``.
Server → client: ``hello`` (catalogue + settings), ``scene`` (static geometry, sent on connect
and whenever the environment changes), ``state`` (streamed at ``stream_hz``), ``episode_end``,
``settings`` and ``error``. Floats in ``state`` are rounded to keep frames small (~2-3 kB).
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from embodied_sim.visualization.scene import SceneDescription

PROTOCOL_VERSION = 1

Mode = Literal["autonomous", "manual"]


class _Command(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class StartCommand(_Command):
    type: Literal["start"]


class PauseCommand(_Command):
    type: Literal["pause"]


class StepCommand(_Command):
    """Advance one control step while paused."""

    type: Literal["step"]


class ResetCommand(_Command):
    type: Literal["reset"]
    seed: int | None = Field(default=None, ge=0, le=2**31 - 1)


class SetSpeedCommand(_Command):
    type: Literal["set_speed"]
    speed: float = Field(ge=0.1, le=20.0)


class SetModeCommand(_Command):
    type: Literal["set_mode"]
    mode: Mode


class SetAgentCommand(_Command):
    type: Literal["set_agent"]
    agent: str = Field(min_length=1, max_length=64)


class SetEnvironmentCommand(_Command):
    type: Literal["set_environment"]
    environment: str = Field(min_length=1, max_length=64)


class SetAutoResetCommand(_Command):
    type: Literal["set_auto_reset"]
    enabled: bool


class ManualDriveCommand(_Command):
    """Tele-operation: normalised forward and turn requests in [-1, 1]."""

    type: Literal["manual"]
    linear: float = Field(ge=-1.0, le=1.0)
    angular: float = Field(ge=-1.0, le=1.0)


Command = Annotated[
    StartCommand
    | PauseCommand
    | StepCommand
    | ResetCommand
    | SetSpeedCommand
    | SetModeCommand
    | SetAgentCommand
    | SetEnvironmentCommand
    | SetAutoResetCommand
    | ManualDriveCommand,
    Field(discriminator="type"),
]
COMMAND_ADAPTER: TypeAdapter[Command] = TypeAdapter(Command)


# ------------------------------------------------------------------ server → client


class CatalogEntry(BaseModel):
    name: str
    description: str


class Settings(BaseModel):
    running: bool
    speed: float
    mode: Mode
    agent: str
    environment: str
    seed: int
    auto_reset: bool
    stream_hz: float
    control_hz: float
    timestep: float


class HelloMessage(BaseModel):
    type: Literal["hello"] = "hello"
    protocol: int = PROTOCOL_VERSION
    agents: list[CatalogEntry]
    environments: list[CatalogEntry]
    settings: Settings


class SettingsMessage(BaseModel):
    type: Literal["settings"] = "settings"
    settings: Settings


class SceneMessage(BaseModel):
    type: Literal["scene"] = "scene"
    scene: SceneDescription


class RobotTelemetry(BaseModel):
    x: float
    y: float
    z: float
    yaw: float
    tilt: float
    speed: float
    yaw_rate: float
    wheel_speed: list[float]
    wheel_target: list[float]
    wheel_torque: list[float]
    encoders: list[float]
    gyro: list[float]
    accel: list[float]
    command: list[float]  # normalised wheel command (left, right)


class CollisionTelemetry(BaseModel):
    in_contact: bool
    count: int
    last: str | None


class AgentTelemetry(BaseModel):
    name: str
    mode: str
    v: float
    omega: float
    path_version: int
    path: list[list[float]] | None  # only when path_version changed for this client
    map_version: int
    map: list[list[float]] | None  # occupied cells, only when map_version changed
    details: dict[str, float | str]


class EpisodeTelemetry(BaseModel):
    id: int
    seed: int
    step: int
    time: float
    reward: float
    goal: str
    goal_x: float
    goal_y: float
    goal_radius: float
    goal_distance: float
    initial_goal_distance: float
    distance_travelled: float
    collisions: int
    status: str


class DoorTelemetry(BaseModel):
    name: str
    opening: float
    open: bool


class StateMessage(BaseModel):
    type: Literal["state"] = "state"
    seq: int
    sim_time: float
    real_time_factor: float
    running: bool
    bodies: list[float]  # flattened [x, y, z, qw, qx, qy, qz] per body, body index order
    robot: RobotTelemetry
    ranges: list[float]
    collision: CollisionTelemetry
    agent: AgentTelemetry
    episode: EpisodeTelemetry
    doors: list[DoorTelemetry]


class EpisodeSummary(BaseModel):
    id: int
    seed: int
    agent: str
    environment: str
    mode: Mode
    status: str
    time: float
    steps: int
    reward: float
    distance_travelled: float
    collisions: int
    path_efficiency: float | None


class EpisodeEndMessage(BaseModel):
    type: Literal["episode_end"] = "episode_end"
    summary: EpisodeSummary
    history: list[EpisodeSummary]


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    message: str
