from __future__ import annotations

import pytest
from pydantic import ValidationError

from embodied_sim import (
    Action,
    EpisodeOverError,
    GenerationError,
    GridWorld,
    GridWorldConfig,
    LayoutError,
    Position,
    shortest_path,
)
from embodied_sim import gridworld as gw_module

CORRIDOR = """
S.#
..#
.G.
"""


def env(layout: str = CORRIDOR, **cfg: float) -> GridWorld:
    return GridWorld(GridWorldConfig.model_validate(cfg), layout=layout)


def test_layout_parsing() -> None:
    e = env()
    obs = e.reset()
    assert (obs.agent, obs.goal, obs.height, obs.width) == (Position(0, 0), Position(2, 1), 3, 3)
    assert obs.walls == frozenset({Position(0, 2), Position(1, 2)})
    assert e.render() == "A.#\n..#\n.G."


@pytest.mark.parametrize(
    ("layout", "match"),
    [
        ("S.\nG", "rectangular"),
        ("S", "at least 2 rows"),
        ("S.\n.x", "invalid character 'x'"),
        ("S.\n..", "exactly one 'S' and one 'G'"),
        ("SS\nG.", "exactly one"),
        ("S#\n#G", "unreachable"),
    ],
)
def test_invalid_layouts(layout: str, match: str) -> None:
    with pytest.raises(LayoutError, match=match):
        GridWorld(layout=layout)


def test_moving_rewards_and_goal_termination() -> None:
    e = env(step_reward=-0.01, goal_reward=1.0)
    e.reset()
    r1 = e.step(Action.DOWN)
    assert (r1.observation.agent, r1.reward, r1.terminated) == (Position(1, 0), -0.01, False)
    e.step(Action.DOWN)
    final = e.step(Action.RIGHT)
    assert final.terminated
    assert not final.truncated
    assert final.reward == pytest.approx(0.99)


@pytest.mark.parametrize("action", [Action.UP, Action.LEFT])
def test_boundary_collision_keeps_position_and_penalises(action: Action) -> None:
    e = env(step_reward=-0.01, collision_reward=-0.1)
    e.reset()
    r = e.step(action)
    assert r.observation.agent == Position(0, 0)
    assert r.reward == pytest.approx(-0.11)
    assert r.info["collided"] is True


def test_wall_collision() -> None:
    e = env()
    e.reset()
    e.step(Action.RIGHT)
    r = e.step(Action.RIGHT)  # (0,2) is a wall
    assert r.observation.agent == Position(0, 1)
    assert r.info["collided"]


def test_time_limit_truncates_not_terminates() -> None:
    e = env(max_steps=2)
    e.reset()
    e.step(Action.UP)
    r = e.step(Action.UP)
    assert (r.terminated, r.truncated, r.observation.step) == (False, True, 2)


def test_reaching_goal_on_last_step_is_termination() -> None:
    e = env(max_steps=3)
    e.reset()
    e.step(Action.DOWN)
    e.step(Action.DOWN)
    r = e.step(Action.RIGHT)
    assert (r.terminated, r.truncated) == (True, False)


def test_step_after_done_and_before_reset_raise() -> None:
    e = env(max_steps=1)
    with pytest.raises(EpisodeOverError):
        e.step(Action.UP)
    with pytest.raises(EpisodeOverError):
        e.render()
    e.reset()
    e.step(Action.UP)
    with pytest.raises(EpisodeOverError):
        e.step(Action.UP)


def test_full_slip_never_executes_the_chosen_action() -> None:
    e = GridWorld(GridWorldConfig(slip_probability=1.0, obstacle_density=0.0))
    e.reset(seed=1)
    for _ in range(50):
        r = e.step(Action.UP)
        assert r.info["executed_action"] is not Action.UP
        assert r.info["slipped"]
        if r.done:
            e.reset(seed=1)


def test_zero_slip_is_deterministic_execution() -> None:
    e = GridWorld(GridWorldConfig(slip_probability=0.0))
    e.reset(seed=1)
    assert not e.step(Action.UP).info["slipped"]


def test_same_seed_same_map_different_seed_different_map() -> None:
    cfg = GridWorldConfig(height=12, width=12)
    a, b, c = GridWorld(cfg).reset(seed=5), GridWorld(cfg).reset(seed=5), GridWorld(cfg).reset(6)
    assert a == b
    assert a != c


def test_generated_maps_are_always_solvable() -> None:
    cfg = GridWorldConfig(height=10, width=10, obstacle_density=0.45)
    for seed in range(200):
        o = GridWorld(cfg).reset(seed=seed)
        assert o.agent != o.goal
        assert o.agent not in o.walls
        assert o.goal not in o.walls
        assert shortest_path(o.agent, o.require_goal(), o.walls, o.height, o.width) is not None


def test_generation_gives_up_after_attempt_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gw_module, "MAX_GENERATION_ATTEMPTS", 3)
    monkeypatch.setattr(gw_module, "shortest_path", lambda *a: None)
    with pytest.raises(GenerationError, match="after 3 attempts"):
        GridWorld().reset(seed=0)


def test_shortest_path_is_optimal_and_handles_trivial_cases() -> None:
    walls = gw_module.walls_from([(0, 1), (1, 1)])
    path = shortest_path(Position(0, 0), Position(0, 2), walls, 3, 3)
    assert path is not None
    assert len(path) == 6  # must go around the wall via row 2
    assert shortest_path(Position(1, 1), Position(1, 1), frozenset(), 3, 3) == []


@pytest.mark.parametrize(
    "cfg",
    [
        {"height": 1},
        {"obstacle_density": 0.9},
        {"slip_probability": 1.5},
        {"goal_reward": 0},
        {"gravity": 9.8},
    ],
)
def test_config_validation(cfg: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        GridWorldConfig.model_validate(cfg)
