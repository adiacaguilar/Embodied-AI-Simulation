"""Binding between the ``diffbot`` MJCF model and Python: actuation and proprioception.

Drive geometry (wheel radius, track width, speed limit) is read from the compiled model, so the
MJCF file is the single source of truth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from embodied_sim.physics.engine import PhysicsEngine
from embodied_sim.robots.interfaces import DriveGeometry, Pose2D, WheelCommand
from embodied_sim.robots.kinematics import wheels_to_unicycle

ROBOT_BODY = "robot"
ROBOT_ROOT_JOINT = "robot_root"
WHEEL_BODIES = ("robot_wheel_left", "robot_wheel_right")
WHEEL_GEOMS = ("robot_wheel_left_geom", "robot_wheel_right_geom")
MOTORS = ("motor_left", "motor_right")


@dataclass(frozen=True, slots=True)
class RobotState:
    """Ground-truth telemetry of the robot (for monitoring, not for agents)."""

    pose: Pose2D
    height: float
    tilt: float  # rad, angle between chassis z-axis and world z
    linear_velocity: tuple[float, float]  # world-frame (vx, vy) [m/s]
    forward_speed: float  # [m/s], body x-axis
    yaw_rate: float  # [rad/s]
    wheel_speeds: tuple[float, float]  # [rad/s]
    wheel_targets: tuple[float, float]  # [rad/s], actuator setpoints
    wheel_torques: tuple[float, float]  # [N m]
    encoders: tuple[float, float]  # wheel angles [rad]
    gyro: tuple[float, float, float]
    accelerometer: tuple[float, float, float]
    odometry: tuple[float, float]  # (v, omega) from wheel speeds


def yaw_from_quaternion(w: float, x: float, y: float, z: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def quaternion_from_yaw(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)])


class DifferentialDriveRobot:
    """Applies wheel commands to the MuJoCo actuators and reads the robot's sensors."""

    def __init__(self, engine: PhysicsEngine) -> None:
        self._engine = engine
        self.body = engine.body_id(ROBOT_BODY)
        self.root_joint = engine.joint_id(ROBOT_ROOT_JOINT)
        self.motors = tuple(engine.actuator_id(n) for n in MOTORS)
        self.body_ids = frozenset(
            b for b in range(engine.model.nbody) if self._is_descendant(b, self.body)
        )
        self.geometry = self._read_geometry()
        self.spawn_height = float(engine.model.body_pos[self.body][2])

    def _is_descendant(self, body: int, root: int) -> bool:
        while body > 0:
            if body == root:
                return True
            body = int(self._engine.model.body_parentid[body])
        return False

    def _read_geometry(self) -> DriveGeometry:
        m, e = self._engine.model, self._engine
        radius = float(m.geom_size[e.geom_id(WHEEL_GEOMS[0])][0])
        left_y = float(m.body_pos[e.body_id(WHEEL_BODIES[0])][1])
        right_y = float(m.body_pos[e.body_id(WHEEL_BODIES[1])][1])
        max_speed = min(abs(v) for v in e.ctrl_range(self.motors[0]))
        return DriveGeometry(
            wheel_radius=radius, wheel_separation=abs(left_y - right_y), max_wheel_speed=max_speed
        )

    # ---------------------------------------------------------------- actuation
    def apply(self, command: WheelCommand) -> None:
        """Set wheel speed targets; the velocity servos then produce (bounded) torque."""
        cmd = command.clipped()
        top = self.geometry.max_wheel_speed
        self._engine.set_ctrl(self.motors[0], cmd.left * top)
        self._engine.set_ctrl(self.motors[1], cmd.right * top)

    def place(self, x: float, y: float, yaw: float) -> None:
        position = np.array([x, y, self.spawn_height])
        self._engine.set_free_joint(self.root_joint, position, quaternion_from_yaw(yaw))

    # ------------------------------------------------------------ proprioception
    def pose(self) -> Pose2D:
        p = self._engine.body_position(self.body)
        q = self._engine.body_quaternion(self.body)
        return Pose2D(float(p[0]), float(p[1]), yaw_from_quaternion(*map(float, q)))

    def state(self) -> RobotState:
        e, d = self._engine, self._engine.data
        p = e.body_position(self.body)
        q = e.body_quaternion(self.body)
        w, x, y, z = map(float, q)
        yaw = yaw_from_quaternion(w, x, y, z)
        tilt = math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y))))
        dof = int(e.model.jnt_dofadr[self.root_joint])
        vx, vy = float(d.qvel[dof]), float(d.qvel[dof + 1])
        wl, wr = float(e.sensor("wheel_left_vel")[0]), float(e.sensor("wheel_right_vel")[0])
        gyro = tuple(float(v) for v in e.sensor("imu_gyro"))
        accel = tuple(float(v) for v in e.sensor("imu_accel"))
        g = self.geometry
        return RobotState(
            pose=Pose2D(float(p[0]), float(p[1]), yaw),
            height=float(p[2]),
            tilt=tilt,
            linear_velocity=(vx, vy),
            forward_speed=vx * math.cos(yaw) + vy * math.sin(yaw),
            yaw_rate=float(gyro[2]),
            wheel_speeds=(wl, wr),
            wheel_targets=(float(d.ctrl[self.motors[0]]), float(d.ctrl[self.motors[1]])),
            wheel_torques=(
                float(e.sensor("motor_left_torque")[0]),
                float(e.sensor("motor_right_torque")[0]),
            ),
            encoders=(float(e.sensor("encoder_left")[0]), float(e.sensor("encoder_right")[0])),
            gyro=(gyro[0], gyro[1], gyro[2]),
            accelerometer=(accel[0], accel[1], accel[2]),
            odometry=wheels_to_unicycle(wl, wr, g.wheel_radius, g.wheel_separation),
        )
