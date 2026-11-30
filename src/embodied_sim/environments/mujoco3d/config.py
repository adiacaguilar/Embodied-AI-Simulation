"""Validated configuration of the 3-D lab."""

from __future__ import annotations

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

#: Bundled environments: name -> (MJCF file stem, description).
ENVIRONMENTS: dict[str, tuple[str, str]] = {
    "facility": (
        "facility",
        "20 x 20 m indoor facility: three rooms, two motorised doors, fixtures, movable objects",
    ),
    "open_arena": ("open_arena", "20 x 20 m open arena with pillars, blocks and crates"),
}

ROBOTS: dict[str, str] = {"diffbot": "diffbot"}


class LabConfig(BaseModel):
    """Physics, control, sensing and task parameters. Bounds cap CPU use and catch typos."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    environment: str = "facility"
    robot: str = "diffbot"
    timestep: float = Field(default=0.002, ge=1e-4, le=0.01, description="physics step [s]")
    control_hz: float = Field(default=20.0, ge=1.0, le=500.0, description="agent decision rate")
    robot_mass: float = Field(default=4.0, gt=0.2, le=50.0, description="chassis mass [kg]")
    max_episode_time: float = Field(default=120.0, gt=0.0, le=3600.0, description="[s]")
    sensor_range: float = Field(default=5.0, gt=0.2, le=30.0, description="[m]")
    range_noise_std: float = Field(default=0.01, ge=0.0, le=0.5, description="[m]")
    pose_noise_std: float = Field(default=0.0, ge=0.0, le=1.0, description="localisation [m]")
    door_trigger_radius: float = Field(default=4.0, ge=0.0, le=20.0, description="[m]")
    collision_penalty: float = Field(default=0.5, ge=0.0)
    goal_reward: float = Field(default=10.0, ge=0.0)
    time_penalty: float = Field(default=0.01, ge=0.0, description="per control step")
    min_goal_distance: float = Field(default=8.0, ge=0.0, description="spawn-goal separation [m]")

    @field_validator("environment")
    @classmethod
    def _known_environment(cls, v: str) -> str:
        if v not in ENVIRONMENTS:
            raise ValueError(f"unknown environment {v!r}; choose from {sorted(ENVIRONMENTS)}")
        return v

    @field_validator("robot")
    @classmethod
    def _known_robot(cls, v: str) -> str:
        if v not in ROBOTS:
            raise ValueError(f"unknown robot {v!r}; choose from {sorted(ROBOTS)}")
        return v

    @model_validator(mode="after")
    def _control_period_is_whole_steps(self) -> Self:
        if self.substeps < 1:
            raise ValueError("control_hz too high for the physics timestep")
        return self

    @property
    def substeps(self) -> int:
        """Physics steps per control step."""
        return round(1.0 / (self.control_hz * self.timestep))

    @property
    def control_dt(self) -> float:
        return self.substeps * self.timestep
