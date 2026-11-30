import pytest

from embodied_sim import (
    LAYOUTS,
    GreedyAgent,
    GridWorld,
    GridWorldConfig,
    PlannerAgent,
    Position,
)


def test_full_observability_has_no_visible_set() -> None:
    assert GridWorld(layout=LAYOUTS["two_rooms"]).reset().visible is None


def test_view_radius_filters_objects_and_hides_distant_goal() -> None:
    obs = GridWorld(GridWorldConfig(view_radius=1), layout=LAYOUTS["two_rooms"]).reset()
    assert obs.agent == Position(1, 1)
    assert obs.visible is not None
    assert len(obs.visible) == 9
    assert obs.goal is None
    assert all(abs(p.row - 1) <= 1 and abs(p.col - 1) <= 1 for p in obs.walls)
    assert obs.keys == frozenset()  # key at (3, 2) is outside radius 1


def test_visible_set_is_clipped_at_the_boundary() -> None:
    obs = GridWorld(GridWorldConfig(view_radius=2), layout="S...\n...G").reset()
    assert obs.visible is not None
    assert len(obs.visible) == 2 * 3  # rows 0-1, cols 0-2
    assert obs.goal is None


def test_goal_appears_when_in_view() -> None:
    obs = GridWorld(GridWorldConfig(view_radius=3), layout="S...\n...G").reset()
    assert obs.goal == Position(1, 3)


@pytest.mark.parametrize("agent", [GreedyAgent(), PlannerAgent()])
def test_full_information_agents_refuse_partial_observations(
    agent: GreedyAgent | PlannerAgent,
) -> None:
    obs = GridWorld(GridWorldConfig(view_radius=1), layout=LAYOUTS["two_rooms"]).reset()
    with pytest.raises(ValueError, match="full observability"):
        agent.act(obs)
