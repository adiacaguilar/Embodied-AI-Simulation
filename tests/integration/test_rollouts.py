"""Environment + agents + rollout harness together, over many seeds."""

import pytest

from embodied_sim import (
    GreedyAgent,
    GridWorld,
    GridWorldConfig,
    PlannerAgent,
    RandomAgent,
    evaluate,
    run_episode,
    shortest_path,
)

SEEDS = range(60)


def test_rollouts_are_reproducible_under_noise() -> None:
    cfg = GridWorldConfig(slip_probability=0.3)
    a = run_episode(GridWorld(cfg), RandomAgent(), seed=11)
    b = run_episode(GridWorld(cfg), RandomAgent(), seed=11)
    assert a == b
    assert len(a.trajectory) == len(a.actions) + 1


def test_planner_is_optimal_without_noise() -> None:
    cfg = GridWorldConfig(height=12, width=12, obstacle_density=0.3)
    for seed in range(30):
        o = GridWorld(cfg).reset(seed=seed)
        optimal = shortest_path(o.agent, o.require_goal(), o.walls, o.height, o.width)
        assert optimal is not None
        result = run_episode(GridWorld(cfg), PlannerAgent(), seed)
        assert result.success
        assert result.steps == len(optimal)


def test_baseline_ordering_holds() -> None:
    cfg = GridWorldConfig(height=10, width=10, obstacle_density=0.25, max_steps=150)
    scores = {
        factory().name: evaluate(lambda: GridWorld(cfg), factory, list(SEEDS))[0]
        for factory in (RandomAgent, GreedyAgent, PlannerAgent)
    }
    assert scores["planner"].success_rate == 1.0
    assert scores["planner"].success_rate > scores["greedy"].success_rate
    assert scores["planner"].success_rate > scores["random"].success_rate
    assert scores["planner"].mean_steps < scores["random"].mean_steps


def test_replanning_survives_slippery_dynamics() -> None:
    cfg = GridWorldConfig(slip_probability=0.2, max_steps=300)
    summary, _ = evaluate(lambda: GridWorld(cfg), PlannerAgent, list(SEEDS))
    assert summary.success_rate == 1.0
    assert summary.mean_steps_on_success is not None


def test_evaluate_requires_seeds_and_reports_no_success() -> None:
    with pytest.raises(ValueError, match="at least one seed"):
        evaluate(GridWorld, RandomAgent, [])
    cfg = GridWorldConfig(max_steps=1)
    summary, episodes = evaluate(lambda: GridWorld(cfg, layout="S..\n..G"), GreedyAgent, [0, 1])
    assert (summary.success_rate, summary.mean_steps_on_success) == (0.0, None)
    assert all(e.truncated for e in episodes)
