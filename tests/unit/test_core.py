import pytest

from embodied_sim import Action, Observation, Position, StepResult


def test_action_deltas_cover_four_directions() -> None:
    assert {a.delta for a in Action} == {(-1, 0), (1, 0), (0, -1), (0, 1)}
    assert Position(2, 2).moved(Action.UP) == Position(1, 2)


def test_manhattan() -> None:
    assert Position(0, 0).manhattan(Position(3, 4)) == 7


@pytest.mark.parametrize(("term", "trunc", "done"), [(1, 0, 1), (0, 1, 1), (0, 0, 0)])
def test_done_is_terminated_or_truncated(term: int, trunc: int, done: int) -> None:
    obs = Observation(Position(0, 0), Position(1, 1), frozenset(), 2, 2, 0)
    assert StepResult(obs, 0.0, bool(term), bool(trunc)).done is bool(done)
