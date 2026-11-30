"""MuJoCo 3-D robotics lab: a differential-drive robot in an indoor facility."""

from embodied_sim.environments.mujoco3d.config import ENVIRONMENTS, LabConfig
from embodied_sim.environments.mujoco3d.doors import DoorController, DoorState
from embodied_sim.environments.mujoco3d.env import EpisodeStats, LabEnvironment, LabStepResult

__all__ = [
    "ENVIRONMENTS",
    "DoorController",
    "DoorState",
    "EpisodeStats",
    "LabConfig",
    "LabEnvironment",
    "LabStepResult",
]
