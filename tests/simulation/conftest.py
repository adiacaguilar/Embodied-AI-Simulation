from __future__ import annotations

import math

import pytest

from embodied_sim.environments.mujoco3d import LabConfig, LabEnvironment


def place(env: LabEnvironment, x: float, y: float, yaw: float = 0.0, settle: int = 100) -> None:
    """Move the robot to a pose (test helper; agents can never do this)."""
    env.robot.place(x, y, yaw)
    env.engine.forward()
    env.engine.step(settle)


@pytest.fixture
def arena() -> LabEnvironment:
    env = LabEnvironment(LabConfig(environment="open_arena", range_noise_std=0.0))
    env.reset(seed=0)
    return env


@pytest.fixture
def facility() -> LabEnvironment:
    env = LabEnvironment(LabConfig(environment="facility", range_noise_std=0.0))
    env.reset(seed=0)
    return env


def heading_error(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2 * math.pi) - math.pi)
