import pytest

from embodied_sim import LAYOUTS, Action, GridWorld, GridWorldConfig, LayoutError, Position
from embodied_sim.gridworld import shortest_path

TINY = """
SKD.G
.....
"""


def test_door_blocks_until_key_is_picked_up() -> None:
    env = GridWorld(GridWorldConfig(key_reward=0.5), layout="S.D.G\n.K...")
    obs = env.reset()
    assert obs.has_key is False
    assert obs.doors == frozenset({Position(0, 2)})
    assert obs.keys == frozenset({Position(1, 1)})
    env.step(Action.RIGHT)
    blocked = env.step(Action.RIGHT)
    assert blocked.info["collided"]
    assert blocked.observation.agent == Position(0, 1)
    got = env.step(Action.DOWN)
    assert got.info["picked_key"]
    assert got.reward == pytest.approx(-0.01 + 0.5)
    assert got.observation.has_key
    assert got.observation.keys == frozenset()
    env.step(Action.UP)
    assert env.step(Action.RIGHT).observation.agent == Position(0, 2)  # through the door


def test_render_shows_keys_and_doors() -> None:
    env = GridWorld(layout=TINY)
    env.reset()
    assert env.render() == "AKD.G\n....."
    env.step(Action.RIGHT)
    assert env.render() == ".AD.G\n....."  # key consumed


@pytest.mark.parametrize(
    ("layout", "match"),
    [("S.D.G\n.....", "doors but no key"), ("SD.KG\n#####", "unreachable")],
)
def test_key_door_layout_validation(layout: str, match: str) -> None:
    with pytest.raises(LayoutError, match=match):
        GridWorld(layout=layout)


def test_key_aware_shortest_path() -> None:
    o = GridWorld(layout=LAYOUTS["two_rooms"]).reset()
    goal = o.require_goal()
    without_key = shortest_path(o.agent, goal, o.walls, o.height, o.width, doors=o.doors)
    with_keys = shortest_path(o.agent, goal, o.walls, o.height, o.width, doors=o.doors, keys=o.keys)
    assert without_key is None
    assert with_keys is not None
    assert len(with_keys) == 8  # S(1,1) -> K(3,2) -> D(3,4) -> G(3,7)


def test_holding_key_initially() -> None:
    assert (
        shortest_path(
            Position(0, 0),
            Position(0, 2),
            frozenset(),
            1,
            3,
            doors=frozenset({Position(0, 1)}),
            has_key=True,
        )
        is not None
    )
