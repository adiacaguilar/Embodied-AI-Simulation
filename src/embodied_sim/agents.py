"""Baseline agents. They define reference points that learned agents must beat."""

from __future__ import annotations

import random
from typing import Protocol

from embodied_sim.core import Action, Observation
from embodied_sim.gridworld import shortest_path


class Agent(Protocol):
    name: str

    def reset(self, seed: int | None = None) -> None:
        """Prepare for a new episode (reseed internal randomness)."""

    def act(self, observation: Observation) -> Action:
        """Choose the next action."""


class RandomAgent:
    name = "random"

    def __init__(self) -> None:
        self._rng = random.Random()  # noqa: S311

    def reset(self, seed: int | None = None) -> None:
        self._rng = random.Random(seed)  # noqa: S311

    def act(self, observation: Observation) -> Action:  # noqa: ARG002 - protocol signature
        return self._rng.choice(list(Action))


class GreedyAgent:
    """Moves to reduce Manhattan distance, ignoring walls. Gets stuck behind obstacles."""

    name = "greedy"

    def reset(self, seed: int | None = None) -> None:
        pass

    def act(self, observation: Observation) -> Action:
        a, g = observation.agent, observation.goal
        if a.row != g.row:
            return Action.DOWN if g.row > a.row else Action.UP
        return Action.RIGHT if g.col > a.col else Action.LEFT


class PlannerAgent:
    """Replans a BFS shortest path from the current position every step.

    Replanning each step (rather than executing a fixed plan) makes it robust to slippery
    dynamics: after an unintended move it simply plans again from where it actually is.
    """

    name = "planner"

    def reset(self, seed: int | None = None) -> None:
        pass

    def act(self, observation: Observation) -> Action:
        o = observation
        path = shortest_path(o.agent, o.goal, o.walls, o.height, o.width)
        if not path:
            return Action.UP  # at goal or unreachable; any action is equivalent
        return path[0]


AGENTS: dict[str, type[RandomAgent] | type[GreedyAgent] | type[PlannerAgent]] = {
    "random": RandomAgent,
    "greedy": GreedyAgent,
    "planner": PlannerAgent,
}
