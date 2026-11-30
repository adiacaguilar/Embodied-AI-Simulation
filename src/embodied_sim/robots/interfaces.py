"""Data passed between the 3-D environment and agents.

Agents receive a :class:`LabObservation` and return a :class:`WheelCommand`. They never see
``MjData`` and cannot move the robot except through its wheel actuators.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Pose2D:
    """Planar pose: position [m] and heading ``yaw`` [rad] (0 = +x, counter-clockwise)."""

    x: float
    y: float
    yaw: float

    def distance_to(self, x: float, y: float) -> float:
        return math.hypot(x - self.x, y - self.y)

    def bearing_to(self, x: float, y: float) -> float:
        """Angle of the point in the robot frame, wrapped to [-pi, pi)."""
        return wrap_angle(math.atan2(y - self.y, x - self.x) - self.yaw)


@dataclass(frozen=True, slots=True)
class DriveGeometry:
    """What a controller needs to know about a differential drive."""

    wheel_radius: float
    wheel_separation: float
    max_wheel_speed: float  # rad/s

    @property
    def max_linear_speed(self) -> float:
        return self.wheel_radius * self.max_wheel_speed

    @property
    def max_angular_speed(self) -> float:
        return 2.0 * self.max_linear_speed / self.wheel_separation


@dataclass(frozen=True, slots=True)
class RangeScan:
    """Distances measured by the proximity sensors, from the sensor origin on the robot.

    ``angles`` are in the robot frame (rad, 0 = forward). A reading equal to ``max_range``
    means nothing was detected within range.
    """

    angles: tuple[float, ...]
    ranges: tuple[float, ...]
    max_range: float

    def min_in_sector(self, center: float, half_width: float) -> float:
        """Smallest reading whose ray lies within ``half_width`` of ``center``."""
        values = [
            r
            for a, r in zip(self.angles, self.ranges, strict=True)
            if abs(wrap_angle(a - center)) <= half_width
        ]
        return min(values, default=self.max_range)


@dataclass(frozen=True, slots=True)
class LabObservation:
    """One observation of the 3-D lab.

    ``pose`` comes from the localisation system (ground truth plus optional noise);
    ``velocity`` is ``(v, omega)`` from wheel-encoder odometry; ``goal`` is the target-zone
    centre in world coordinates and ``goal_radius`` its radius.
    """

    time: float
    step: int
    pose: Pose2D
    velocity: tuple[float, float]
    scan: RangeScan
    goal: tuple[float, float]
    goal_radius: float
    drive: DriveGeometry
    in_collision: bool = False


@dataclass(frozen=True, slots=True)
class VelocityCommand:
    """Body-frame velocity request: forward speed ``v`` [m/s] and yaw rate ``omega`` [rad/s]."""

    v: float
    omega: float


@dataclass(frozen=True, slots=True)
class WheelCommand:
    """Normalised wheel speed targets in [-1, 1] (fraction of the maximum wheel speed)."""

    left: float
    right: float

    def clipped(self) -> WheelCommand:
        if not (math.isfinite(self.left) and math.isfinite(self.right)):
            raise ValueError("wheel command must be finite")
        return WheelCommand(max(-1.0, min(1.0, self.left)), max(-1.0, min(1.0, self.right)))


STOP = WheelCommand(0.0, 0.0)


def wrap_angle(angle: float) -> float:
    """Wrap to [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
