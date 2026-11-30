"""Robot descriptions, kinematics and the shared observation/command types of the 3-D lab.

``interfaces`` and ``kinematics`` are pure Python (no MuJoCo), so agents can depend on them
without importing the physics engine.
"""

from embodied_sim.robots.interfaces import (
    DriveGeometry,
    LabObservation,
    Pose2D,
    RangeScan,
    VelocityCommand,
    WheelCommand,
)
from embodied_sim.robots.kinematics import (
    unicycle_to_wheels,
    velocity_to_wheel_command,
    wheels_to_unicycle,
)

__all__ = [
    "DriveGeometry",
    "LabObservation",
    "Pose2D",
    "RangeScan",
    "VelocityCommand",
    "WheelCommand",
    "unicycle_to_wheels",
    "velocity_to_wheel_command",
    "wheels_to_unicycle",
]
