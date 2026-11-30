"""Environment contract shared by every simulator in this package.

Semantics follow the widely used Gymnasium convention:

* ``terminated`` — the episode reached a terminal state of the MDP (e.g. goal reached).
  Bootstrapping from the next state is *not* appropriate.
* ``truncated`` — the episode was cut off for an external reason (time limit). The state is
  not terminal; learning algorithms should still bootstrap.

Conflating the two is a classic source of biased value estimates, so they are kept distinct.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Protocol


class Action(IntEnum):
    UP = 0
    RIGHT = 1
    DOWN = 2
    LEFT = 3

    @property
    def delta(self) -> tuple[int, int]:
        return _DELTAS[self]


_DELTAS: dict[Action, tuple[int, int]] = {
    Action.UP: (-1, 0),
    Action.RIGHT: (0, 1),
    Action.DOWN: (1, 0),
    Action.LEFT: (0, -1),
}


@dataclass(frozen=True, slots=True, order=True)
class Position:
    row: int
    col: int

    def moved(self, action: Action) -> Position:
        dr, dc = action.delta
        return Position(self.row + dr, self.col + dc)

    def manhattan(self, other: Position) -> int:
        return abs(self.row - other.row) + abs(self.col - other.col)


@dataclass(frozen=True, slots=True)
class Observation:
    """Fully observable state. ``walls`` is shared and immutable across an episode."""

    agent: Position
    goal: Position
    walls: frozenset[Position]
    height: int
    width: int
    step: int


@dataclass(frozen=True, slots=True)
class StepResult:
    observation: Observation
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


class Environment(Protocol):
    def reset(self, seed: int | None = None) -> Observation:
        """Start a new episode. The same seed must reproduce the same episode exactly."""

    def step(self, action: Action) -> StepResult:
        """Advance one timestep. Raises EpisodeOverError after the episode has ended."""
