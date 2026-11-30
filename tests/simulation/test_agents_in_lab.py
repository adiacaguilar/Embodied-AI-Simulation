"""Closed-loop agent behaviour in the physics lab (deterministic, seeded)."""

from __future__ import annotations

import functools

import pytest

from embodied_sim.agents.mobile import (
    MOBILE_AGENTS,
    MemoryExplorerAgent,
    RandomAgent,
    ReactiveNavigationAgent,
)
from embodied_sim.environments.mujoco3d import LabConfig, LabEnvironment
from embodied_sim.evaluation.lab import evaluate_lab, run_lab_episode

SEEDS = [0, 1, 2, 3]


@pytest.fixture(scope="module")
def facility_results() -> dict[str, float]:
    env_factory = functools.partial(LabEnvironment, LabConfig(environment="facility"))
    rates = {}
    for name in ("random", "explorer"):
        summary, _ = evaluate_lab(env_factory, MOBILE_AGENTS[name], SEEDS)
        rates[name] = summary.success_rate
    return rates


def test_explorer_reaches_goals_in_the_multi_room_facility(
    facility_results: dict[str, float],
) -> None:
    assert facility_results["explorer"] == 1.0


def test_random_agent_is_a_lower_bound(facility_results: dict[str, float]) -> None:
    assert facility_results["random"] < facility_results["explorer"]


def test_reactive_agent_solves_open_arena_episode() -> None:
    env = LabEnvironment(LabConfig(environment="open_arena"))
    result = run_lab_episode(env, ReactiveNavigationAgent(), seed=0)
    assert result.success
    assert result.trajectory[0] != result.trajectory[-1]


def test_episodes_are_reproducible() -> None:
    env = LabEnvironment(LabConfig(environment="facility", max_episode_time=20))
    a = run_lab_episode(env, MemoryExplorerAgent(), seed=5)
    b = run_lab_episode(env, MemoryExplorerAgent(), seed=5)
    assert a == b


def test_parallel_evaluation_equals_serial() -> None:
    factory = functools.partial(
        LabEnvironment, LabConfig(environment="open_arena", max_episode_time=10)
    )
    serial = evaluate_lab(factory, RandomAgent, [0, 1, 2, 3])
    parallel = evaluate_lab(factory, RandomAgent, [0, 1, 2, 3], workers=2)
    assert parallel == serial


def test_evaluate_rejects_bad_arguments() -> None:
    factory = functools.partial(LabEnvironment, LabConfig())
    with pytest.raises(ValueError, match="seed"):
        evaluate_lab(factory, RandomAgent, [])
    with pytest.raises(ValueError, match="workers"):
        evaluate_lab(factory, RandomAgent, [0], workers=0)
