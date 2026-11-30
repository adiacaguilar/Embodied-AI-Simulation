from __future__ import annotations

import math

import pytest

from embodied_sim.robots import (
    DriveGeometry,
    Pose2D,
    RangeScan,
    VelocityCommand,
    WheelCommand,
    unicycle_to_wheels,
    velocity_to_wheel_command,
    wheels_to_unicycle,
)
from embodied_sim.robots.interfaces import wrap_angle

DRIVE = DriveGeometry(wheel_radius=0.06, wheel_separation=0.36, max_wheel_speed=12.0)


@pytest.mark.parametrize(("v", "w"), [(0.3, 0.0), (0.0, 1.0), (0.2, -0.7), (-0.1, 0.4)])
def test_unicycle_round_trip(v: float, w: float) -> None:
    left, right = unicycle_to_wheels(v, w, 0.06, 0.36)
    assert wheels_to_unicycle(left, right, 0.06, 0.36) == pytest.approx((v, w))


def test_turning_left_spins_right_wheel_faster() -> None:
    left, right = unicycle_to_wheels(0.2, 1.0, 0.06, 0.36)
    assert right > left


def test_saturation_preserves_curvature() -> None:
    cmd = velocity_to_wheel_command(VelocityCommand(2.0, 2.0), DRIVE)
    assert max(abs(cmd.left), abs(cmd.right)) == pytest.approx(1.0)
    v, w = wheels_to_unicycle(cmd.left * 12, cmd.right * 12, 0.06, 0.36)
    assert w / v == pytest.approx(1.0)


def test_unsaturated_command_is_exact() -> None:
    cmd = velocity_to_wheel_command(VelocityCommand(0.36, 0.0), DRIVE)
    assert cmd == WheelCommand(pytest.approx(0.5), pytest.approx(0.5))  # type: ignore[arg-type]


def test_drive_limits() -> None:
    assert DRIVE.max_linear_speed == pytest.approx(0.72)
    assert DRIVE.max_angular_speed == pytest.approx(4.0)


def test_wheel_command_clipping() -> None:
    assert WheelCommand(3, -3).clipped() == WheelCommand(1, -1)
    with pytest.raises(ValueError, match="finite"):
        WheelCommand(math.inf, 0).clipped()


def test_pose_geometry() -> None:
    pose = Pose2D(1.0, 1.0, math.pi / 2)
    assert pose.distance_to(4.0, 5.0) == pytest.approx(5.0)
    assert pose.bearing_to(1.0, 3.0) == pytest.approx(0.0)
    assert pose.bearing_to(0.0, 1.0) == pytest.approx(math.pi / 2)


def test_wrap_angle() -> None:
    assert wrap_angle(3 * math.pi / 2) == pytest.approx(-math.pi / 2)
    assert wrap_angle(-3 * math.pi / 2) == pytest.approx(math.pi / 2)


def test_range_scan_sector_minimum() -> None:
    scan = RangeScan(angles=(0.0, 0.5, math.pi), ranges=(2.0, 1.0, 0.3), max_range=5.0)
    assert scan.min_in_sector(0.0, 0.6) == 1.0
    assert scan.min_in_sector(math.pi, 0.1) == 0.3
    assert scan.min_in_sector(-math.pi / 2, 0.1) == 5.0
