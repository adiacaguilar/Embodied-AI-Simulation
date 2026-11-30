"""The robot moves because MuJoCo integrates wheel torques and contact forces, not because its
coordinates are written. These tests check physically meaningful behaviour."""

from __future__ import annotations

import math

import pytest

from embodied_sim.environments.mujoco3d import LabConfig, LabEnvironment
from embodied_sim.robots import WheelCommand
from tests.simulation.conftest import heading_error, place


def drive(env: LabEnvironment, left: float, right: float, seconds: float) -> None:
    for _ in range(round(seconds / env.config.control_dt)):
        env.step(WheelCommand(left, right))


def test_gravity_brings_dropped_robot_to_rest_on_the_floor(arena: LabEnvironment) -> None:
    arena.robot.place(0.0, -8.0, 0.0)
    arena.engine.data.qpos[int(arena.engine.model.jnt_qposadr[arena.robot.root_joint]) + 2] = 0.6
    arena.engine.forward()
    arena.engine.step(1000)  # 2 s
    state = arena.robot_state()
    assert state.height == pytest.approx(arena.robot.spawn_height, abs=0.01)
    assert state.tilt < math.radians(2)


def test_equal_wheel_speeds_drive_straight_at_wheel_speed(arena: LabEnvironment) -> None:
    place(arena, 0.0, -8.0, 0.0)
    start = arena.robot.pose()
    drive(arena, 0.5, 0.5, 3.0)
    end = arena.robot.pose()
    g = arena.robot.geometry
    expected_speed = 0.5 * g.max_wheel_speed * g.wheel_radius
    assert end.x - start.x == pytest.approx(expected_speed * 3.0, rel=0.1)  # spin-up costs a bit
    assert abs(end.y - start.y) < 0.05
    assert heading_error(end.yaw, start.yaw) < math.radians(2)
    assert arena.robot_state().forward_speed == pytest.approx(expected_speed, rel=0.05)


def test_opposite_wheel_speeds_turn_in_place(arena: LabEnvironment) -> None:
    place(arena, 0.0, -8.0, 0.0)
    drive(arena, -0.3, 0.3, 1.0)
    state = arena.robot_state()
    assert math.hypot(state.pose.x, state.pose.y + 8.0) < 0.05
    assert state.pose.yaw > math.radians(40)  # counter-clockwise
    assert state.yaw_rate > 0


def test_friction_stops_the_robot_when_motors_stop(arena: LabEnvironment) -> None:
    place(arena, 0.0, -8.0, 0.0)
    drive(arena, 0.8, 0.8, 1.0)
    assert arena.robot_state().forward_speed > 0.3
    drive(arena, 0.0, 0.0, 1.0)
    assert abs(arena.robot_state().forward_speed) < 0.01


def test_walls_stop_the_robot_and_register_a_collision(arena: LabEnvironment) -> None:
    place(arena, 8.0, -8.0, 0.0)  # facing the east wall (inner face at x = 10)
    drive(arena, 1.0, 1.0, 6.0)
    pose = arena.robot.pose()
    assert 9.0 < pose.x < 10.0 - 0.19  # chassis half-length is 0.2 m: it never passes through
    assert arena.collisions.count >= 1
    assert arena.collisions.last_contact == "wall_east"
    assert arena.stats.collisions == arena.collisions.count


def test_heavier_chassis_accelerates_more_slowly() -> None:
    speeds = {}
    for mass in (2.0, 25.0):
        env = LabEnvironment(LabConfig(environment="open_arena", robot_mass=mass))
        env.reset(seed=0)
        place(env, 0.0, -8.0, 0.0)
        drive(env, 1.0, 1.0, 0.25)
        speeds[mass] = env.robot_state().forward_speed
    assert speeds[25.0] < 0.7 * speeds[2.0]


def test_robot_can_push_movable_objects(arena: LabEnvironment) -> None:
    crate = arena.engine.body_id("movable_crate_1")
    crate_x, crate_y = (float(v) for v in arena.engine.body_position(crate)[:2])
    place(arena, crate_x - 1.0, crate_y, 0.0)
    drive(arena, 0.6, 0.6, 8.0)  # a 3 kg crate at mu = 0.7 needs ~20 N: slow, but it moves
    moved = arena.engine.body_position(crate)
    assert math.hypot(moved[0] - crate_x, moved[1] - crate_y) > 0.4
    assert arena.collisions.last_contact == "movable_crate_1"


def test_doors_open_when_the_robot_approaches(facility: LabEnvironment) -> None:
    assert [d.opening for d in facility.door_states()] == [0.0, 0.0]
    place(facility, 0.5, -4.4, 0.0)  # 1.6 m west of door_d1
    drive(facility, 0.0, 0.0, 2.0)
    doors = {d.name: d for d in facility.door_states()}
    assert doors["door_d1"].commanded_open
    assert doors["door_d1"].opening > 0.9
    assert doors["door_d2"].opening < 0.05
    place(facility, -3.0, -8.0, 0.0)  # far from both doors
    drive(facility, 0.0, 0.0, 3.0)
    assert all(d.opening < 0.05 for d in facility.door_states())


def test_robot_drives_through_an_open_doorway(facility: LabEnvironment) -> None:
    place(facility, -1.0, -4.4, 0.0)
    drive(facility, 0.7, 0.7, 9.0)
    assert facility.robot.pose().x > 3.0  # crossed the x = 2 wall through door_d1
    assert facility.collisions.count == 0


def test_physics_timestep_is_configurable() -> None:
    env = LabEnvironment(LabConfig(timestep=0.001, control_hz=50))
    assert env.engine.timestep == pytest.approx(0.001)
    assert env.config.substeps == 20
    env.reset(seed=0)
    env.step(WheelCommand(0.0, 0.0))
    assert env.engine.time == pytest.approx(0.02)
