"""Differential-drive kinematics (the actuation stage shared by every agent)."""

from __future__ import annotations

from embodied_sim.robots.interfaces import DriveGeometry, VelocityCommand, WheelCommand


def unicycle_to_wheels(
    v: float, omega: float, wheel_radius: float, wheel_separation: float
) -> tuple[float, float]:
    """Wheel angular velocities (left, right) [rad/s] realising body velocity (v, omega)."""
    half = wheel_separation / 2.0
    return (v - omega * half) / wheel_radius, (v + omega * half) / wheel_radius


def wheels_to_unicycle(
    left: float, right: float, wheel_radius: float, wheel_separation: float
) -> tuple[float, float]:
    """Body velocity (v, omega) from wheel angular velocities (left, right) [rad/s]."""
    v = wheel_radius * (left + right) / 2.0
    omega = wheel_radius * (right - left) / wheel_separation
    return v, omega


def velocity_to_wheel_command(cmd: VelocityCommand, drive: DriveGeometry) -> WheelCommand:
    """Convert a body velocity into a normalised wheel command.

    If either wheel would exceed its limit, both are scaled down together, which preserves
    the path curvature (the robot slows down instead of turning less).
    """
    left, right = unicycle_to_wheels(cmd.v, cmd.omega, drive.wheel_radius, drive.wheel_separation)
    scale = max(abs(left), abs(right), drive.max_wheel_speed)
    return WheelCommand(left / scale, right / scale)
