"""MJCF composition against the bundled model files (filesystem)."""

from __future__ import annotations

from pathlib import Path

import pytest

from embodied_sim.physics import ModelError, compose_scene, model_path


def test_compose_scene_merges_robot_and_overrides() -> None:
    xml = compose_scene(
        model_path("environments", "open_arena"),
        model_path("robots", "diffbot"),
        chassis_mass=7.5,
        timestep=0.004,
    )
    assert 'name="robot_chassis"' in xml
    assert 'mass="7.5"' in xml
    assert 'timestep="0.004"' in xml
    assert "<rangefinder" in xml
    assert 'model="open_arena+diffbot"' in xml


def test_missing_and_malformed_models(tmp_path: Path) -> None:
    with pytest.raises(ModelError, match="no bundled"):
        model_path("robots", "nope")
    bad = tmp_path / "bad.xml"
    bad.write_text("<mujoco><worldbody>", encoding="utf-8")
    with pytest.raises(ModelError, match="malformed"):
        compose_scene(bad, model_path("robots", "diffbot"))
    other = tmp_path / "other.xml"
    other.write_text("<robot/>", encoding="utf-8")
    with pytest.raises(ModelError, match="root element"):
        compose_scene(other, model_path("robots", "diffbot"))
    no_chassis = tmp_path / "empty.xml"
    no_chassis.write_text("<mujoco/>", encoding="utf-8")
    with pytest.raises(ModelError, match="robot_chassis"):
        compose_scene(model_path("environments", "open_arena"), no_chassis, chassis_mass=1.0)
