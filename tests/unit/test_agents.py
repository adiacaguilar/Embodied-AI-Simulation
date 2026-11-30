from embodied_sim import Action, GreedyAgent, Observation, PlannerAgent, Position, RandomAgent

WALLS = frozenset({Position(0, 1), Position(1, 1)})


def obs(agent: Position, goal: Position, walls: frozenset[Position] = frozenset()) -> Observation:
    return Observation(agent, goal, walls, 3, 3, 0)


def test_random_agent_is_reproducible_per_seed() -> None:
    a, b = RandomAgent(), RandomAgent()
    a.reset(seed=4)
    b.reset(seed=4)
    o = obs(Position(0, 0), Position(2, 2))
    assert [a.act(o) for _ in range(20)] == [b.act(o) for _ in range(20)]


def test_greedy_reduces_distance_and_ignores_walls() -> None:
    g = GreedyAgent()
    g.reset()
    assert g.act(obs(Position(0, 0), Position(2, 0))) is Action.DOWN
    assert g.act(obs(Position(2, 2), Position(0, 2))) is Action.UP
    assert g.act(obs(Position(0, 0), Position(0, 2), WALLS)) is Action.RIGHT  # into the wall
    assert g.act(obs(Position(0, 2), Position(0, 0))) is Action.LEFT


def test_planner_routes_around_walls_and_handles_goal() -> None:
    p = PlannerAgent()
    p.reset()
    assert p.act(obs(Position(0, 0), Position(0, 2), WALLS)) is Action.DOWN
    assert p.act(obs(Position(1, 1), Position(1, 1))) is Action.UP  # already at goal
