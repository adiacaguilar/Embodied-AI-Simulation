"""Explorer under partial observability, and key/door tasks, over layouts and random maps."""

import pytest

from embodied_sim import (
    LAYOUTS,
    ExplorerAgent,
    GridWorld,
    GridWorldConfig,
    PlannerAgent,
    evaluate,
    run_episode,
    shortest_path,
)


@pytest.mark.parametrize("name", sorted(LAYOUTS))
def test_planner_solves_layouts_optimally(name: str) -> None:
    env = GridWorld(layout=LAYOUTS[name])
    o = env.reset()
    optimal = shortest_path(
        o.agent, o.require_goal(), o.walls, o.height, o.width, doors=o.doors, keys=o.keys
    )
    assert optimal is not None
    result = run_episode(env, PlannerAgent(), seed=0)
    assert result.success
    assert result.steps == len(optimal)


@pytest.mark.parametrize("name", sorted(LAYOUTS))
@pytest.mark.parametrize("radius", [1, 2])
def test_explorer_solves_every_layout_from_a_small_view(name: str, radius: int) -> None:
    env = GridWorld(GridWorldConfig(view_radius=radius, max_steps=500), layout=LAYOUTS[name])
    result = run_episode(env, ExplorerAgent(), seed=0)
    assert result.success, f"{name} r={radius} failed after {result.steps} steps"


def test_explorer_is_complete_on_random_partially_observable_maps() -> None:
    cfg = GridWorldConfig(height=10, width=10, obstacle_density=0.3, view_radius=2, max_steps=600)
    summary, episodes = evaluate(lambda: GridWorld(cfg), ExplorerAgent, list(range(40)))
    assert summary.success_rate == 1.0, [e.seed for e in episodes if not e.success]


def test_explorer_with_full_view_matches_the_planner() -> None:
    cfg = GridWorldConfig(height=10, width=10, obstacle_density=0.3)
    for seed in range(15):
        explorer = run_episode(GridWorld(cfg), ExplorerAgent(), seed)
        planner = run_episode(GridWorld(cfg), PlannerAgent(), seed)
        assert explorer.steps == planner.steps


def test_partial_observability_costs_steps() -> None:
    def mean_steps(radius: int | None) -> float:
        cfg = GridWorldConfig(
            height=12, width=12, obstacle_density=0.25, view_radius=radius, max_steps=800
        )
        return evaluate(lambda: GridWorld(cfg), ExplorerAgent, list(range(30)))[0].mean_steps

    assert mean_steps(None) < mean_steps(3) < mean_steps(1)


def test_explorer_explores_for_a_key_when_the_visible_goal_is_behind_a_door() -> None:
    # Goal and door are in view at the start; the key (row 4) is not. The only route to the
    # goal is through the door, so the explorer must leave the goal and search for the key.
    layout = """
    S#G
    .#.
    ..D
    ...
    K..
    """
    env = GridWorld(GridWorldConfig(view_radius=2, max_steps=100), layout=layout)
    first = env.reset()
    assert first.goal is not None
    assert first.keys == frozenset()
    result = run_episode(env, ExplorerAgent(), seed=0)
    assert result.success
    assert any(p.row == 4 for p in result.trajectory)  # it went and fetched the key
