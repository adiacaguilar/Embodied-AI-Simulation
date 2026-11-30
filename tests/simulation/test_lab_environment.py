from __future__ import annotations

import math

import numpy as np
import pytest

from embodied_sim.environments.mujoco3d import LabConfig, LabEnvironment
from embodied_sim.errors import EpisodeOverError
from embodied_sim.robots import WheelCommand
from tests.simulation.conftest import place


def rollout(seed: int, steps: int = 60) -> tuple[list[object], np.ndarray]:
    env = LabEnvironment()
    env.reset(seed=seed)
    observations: list[object] = [
        env.step(WheelCommand(0.8, 0.6 + 0.01 * (i % 7))).observation for i in range(steps)
    ]
    return observations, np.array(env.engine.data.qpos, copy=True)


def test_same_seed_reproduces_episode_bit_for_bit() -> None:
    a, qa = rollout(7)
    b, qb = rollout(7)
    assert a == b
    assert np.array_equal(qa, qb)


def test_different_seeds_produce_different_episodes() -> None:
    a, _ = rollout(1, steps=2)
    b, _ = rollout(2, steps=2)
    assert a != b


def test_reset_samples_spawn_and_goal_far_apart() -> None:
    env = LabEnvironment()
    for seed in range(15):
        obs = env.reset(seed=seed)
        assert obs.pose.distance_to(*obs.goal) >= env.config.min_goal_distance
        assert obs.step == 0
        assert obs.time == 0.0
        assert env.active


def test_observation_contents(arena: LabEnvironment) -> None:
    place(arena, 8.0, -8.0, 0.0)
    obs = arena.step(WheelCommand(0.0, 0.0)).observation
    assert len(obs.scan.ranges) == len(obs.scan.angles) == 12
    forward = obs.scan.ranges[obs.scan.angles.index(0.0)]
    assert forward == pytest.approx(2.0, abs=0.02)  # east wall inner face at x = 10
    assert all(0.0 <= r <= obs.scan.max_range for r in obs.scan.ranges)
    assert obs.drive.wheel_radius == pytest.approx(0.06)
    assert obs.drive.wheel_separation == pytest.approx(0.36)
    assert obs.goal_radius > 0


def test_goal_reached_terminates_with_bonus(arena: LabEnvironment) -> None:
    gx, gy = arena.goal.x, arena.goal.y
    place(arena, gx - 0.9, gy, 0.0)
    result = None
    for _ in range(60):
        result = arena.step(WheelCommand(0.4, 0.4))
        if result.done:
            break
    assert result is not None
    assert result.terminated
    assert not result.truncated
    assert result.reward > arena.config.goal_reward - 1
    assert arena.stats.status == "success"
    with pytest.raises(EpisodeOverError):
        arena.step(WheelCommand(0.0, 0.0))


def test_time_limit_truncates() -> None:
    env = LabEnvironment(LabConfig(environment="open_arena", max_episode_time=1.0))
    env.reset(seed=0)
    results = [env.step(WheelCommand(0.0, 0.0)) for _ in range(20)]
    assert results[-1].truncated
    assert not results[-1].terminated
    assert not any(r.done for r in results[:-1])
    assert env.stats.status == "timeout"


def test_progress_reward_is_positive_towards_goal(arena: LabEnvironment) -> None:
    gx, gy = arena.goal.x, arena.goal.y
    yaw = math.atan2(gy, gx)
    place(arena, gx - 5 * math.cos(yaw), gy - 5 * math.sin(yaw), yaw)
    arena.stats.goal_distance = arena.robot.pose().distance_to(gx, gy)
    rewards = [arena.step(WheelCommand(0.6, 0.6)).reward for _ in range(20)]
    assert sum(rewards) > 0


def test_wheel_commands_are_clipped_and_validated(arena: LabEnvironment) -> None:
    arena.step(WheelCommand(5.0, -5.0))
    assert arena.last_command == WheelCommand(1.0, -1.0)
    with pytest.raises(ValueError, match="finite"):
        arena.step(WheelCommand(math.nan, 0.0))


def test_sensor_noise_is_seeded() -> None:
    def scan(seed: int) -> tuple[float, ...]:
        env = LabEnvironment(LabConfig(range_noise_std=0.05))
        return env.reset(seed=seed).scan.ranges

    assert scan(3) == scan(3)


def test_pose_noise_option() -> None:
    env = LabEnvironment(LabConfig(pose_noise_std=0.5))
    obs = env.reset(seed=1)
    truth = env.robot.pose()
    assert (obs.pose.x, obs.pose.y) != (truth.x, truth.y)
