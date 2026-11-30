"""Grid-world baseline agents. They define reference points that learned agents must beat."""

from __future__ import annotations

import random
from typing import Protocol

from embodied_sim.core import Action, Observation, Position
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
        a, g = observation.agent, observation.require_goal()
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
        path = shortest_path(
            o.agent,
            o.require_goal(),
            o.walls,
            o.height,
            o.width,
            doors=o.doors,
            keys=o.keys,
            has_key=o.has_key,
        )
        if not path:
            return Action.UP  # at goal or unreachable; any action is equivalent
        return path[0]


class ExplorerAgent:
    """Acts under partial observability by remembering what it has seen.

    Memory: walls, doors and keys observed so far, every cell seen, and the goal once spotted.
    Planning is *optimistic*: unseen cells are assumed free. If the goal is known, it plans
    a key-aware shortest path to it on the remembered map; otherwise it walks to the nearest
    unseen cell (frontier exploration). Wrong assumptions are corrected as cells come into view.
    """

    name = "explorer"

    def __init__(self) -> None:
        self.reset()

    def reset(self, seed: int | None = None) -> None:  # noqa: ARG002 - deterministic agent
        self._walls: set[Position] = set()
        self._doors: set[Position] = set()
        self._keys: set[Position] = set()
        self._seen: set[Position] = set()
        self._goal: Position | None = None

    def _remember(self, o: Observation) -> None:
        visible = (
            o.visible
            if o.visible is not None
            else frozenset(Position(r, c) for r in range(o.height) for c in range(o.width))
        )
        self._seen |= visible
        self._walls = (self._walls - visible) | set(o.walls)
        self._doors = (self._doors - visible) | set(o.doors)
        self._keys = (self._keys - visible) | set(o.keys)
        if o.goal is not None:
            self._goal = o.goal

    def act(self, observation: Observation) -> Action:
        o = observation
        self._remember(o)
        walls, doors, keys = frozenset(self._walls), frozenset(self._doors), frozenset(self._keys)
        if self._goal is not None:
            path = shortest_path(
                o.agent,
                self._goal,
                walls,
                o.height,
                o.width,
                doors=doors,
                keys=keys,
                has_key=o.has_key,
            )
            if path:
                return path[0]
        frontier = [
            Position(r, c)
            for r in range(o.height)
            for c in range(o.width)
            if Position(r, c) not in self._seen
        ]
        best: list[Action] | None = None
        for target in sorted(frontier, key=o.agent.manhattan):
            path = shortest_path(
                o.agent, target, walls, o.height, o.width, doors=doors, keys=keys, has_key=o.has_key
            )
            if path and (best is None or len(path) < len(best)):
                best = path
            if best is not None and len(best) <= o.agent.manhattan(target):
                break  # sorted by lower bound: nothing later can be shorter
        return best[0] if best else Action.UP


AGENTS: dict[
    str, type[RandomAgent] | type[GreedyAgent] | type[PlannerAgent] | type[ExplorerAgent]
] = {
    "random": RandomAgent,
    "greedy": GreedyAgent,
    "planner": PlannerAgent,
    "explorer": ExplorerAgent,
}
