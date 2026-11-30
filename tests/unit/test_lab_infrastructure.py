from __future__ import annotations

import json
import logging
import sys

import numpy as np
import pytest

from embodied_sim.api.logging_setup import JsonFormatter, configure_logging
from embodied_sim.physics import ModelError, PhysicsEngine
from embodied_sim.sensors import RangeSensorArray

MINIMAL = """<mujoco><worldbody><body name="b"><joint name="hinge"/><geom size="0.1"/></body>
<body name="free_body" pos="0 0 1"><freejoint name="f"/><geom size="0.1"/></body>
</worldbody></mujoco>"""


def test_json_formatter_includes_extra_fields() -> None:
    record = logging.LogRecord("lab", logging.INFO, __file__, 1, "episode %s", (3,), None)
    record.seed = 42
    payload = json.loads(JsonFormatter().format(record))
    assert payload["msg"] == "episode 3"
    assert payload["seed"] == 42
    assert payload["level"] == "info"
    assert payload["logger"] == "lab"


def _fail() -> None:
    raise RuntimeError("boom")


def test_json_formatter_includes_exceptions() -> None:
    try:
        _fail()
    except RuntimeError:
        record = logging.LogRecord("lab", logging.ERROR, __file__, 1, "failed", (), sys.exc_info())
    assert "boom" in json.loads(JsonFormatter().format(record))["exc"]


def test_configure_logging_installs_one_handler() -> None:
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        configure_logging("debug")
        configure_logging("warning", json_format=False)
        assert len(root.handlers) == 1
        assert root.level == logging.WARNING
    finally:
        root.handlers[:], level = saved
        root.setLevel(level)


def test_engine_rejects_invalid_xml_and_unknown_names() -> None:
    with pytest.raises(ModelError, match="rejected"):
        PhysicsEngine("<mujoco><worldbody><geom type='nonsense'/></worldbody></mujoco>")
    engine = PhysicsEngine(MINIMAL)
    with pytest.raises(ModelError, match="no body"):
        engine.body_id("ghost")
    with pytest.raises(ModelError, match="not a free joint"):
        engine.set_free_joint(engine.joint_id("hinge"), np.zeros(3), np.array([1.0, 0, 0, 0]))
    assert engine.free_joint_of(engine.body_id("b")) is None
    assert engine.free_joint_of(engine.body_id("free_body")) == engine.joint_id("f")


def test_range_sensor_requires_rangefinders() -> None:
    engine = PhysicsEngine(MINIMAL)
    with pytest.raises(ValueError, match="rangefinder"):
        RangeSensorArray(engine, max_range=5, noise_std=0)
    with pytest.raises(ValueError, match="max_range"):
        RangeSensorArray(engine, max_range=0, noise_std=0)
