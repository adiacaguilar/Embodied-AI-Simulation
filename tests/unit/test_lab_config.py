from __future__ import annotations

import pytest
from pydantic import ValidationError

from embodied_sim.environments.mujoco3d import ENVIRONMENTS, LabConfig


def test_defaults() -> None:
    cfg = LabConfig()
    assert cfg.substeps == 25
    assert cfg.control_dt == pytest.approx(0.05)
    assert set(ENVIRONMENTS) == {"facility", "open_arena"}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"environment": "moon"},
        {"robot": "tank"},
        {"timestep": 0.5},
        {"robot_mass": 0},
        {"control_hz": 400, "timestep": 0.01},
        {"unknown": 1},
    ],
)
def test_invalid_configs_are_rejected(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        LabConfig(**kwargs)
