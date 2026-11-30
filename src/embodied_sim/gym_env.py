"""Gymnasium adapter (requires the ``gym`` extra: ``uv sync --extra gym``).

Exposes a :class:`~embodied_sim.gridworld.GridWorld` as a standard ``gymnasium.Env`` so
it can be used with RL libraries. The observation is a fixed-shape dict of NumPy arrays:

* ``agent``: (row, col)
* ``goal``: (row, col), or (-1, -1) when not visible under partial observability
* ``has_key``: 0/1
* ``grid``: (height, width) int8 map, where 0 is free or unknown, 1 wall, 2 door, 3 key, and 4 goal.
  Under partial observability only currently visible objects are drawn.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from embodied_sim.core import Action, Observation
from embodied_sim.gridworld import GridWorld

FREE, WALL, DOOR, KEY, GOAL = 0, 1, 2, 3, 4

ObsDict = dict[str, np.ndarray[Any, Any]]


class GridWorldGymEnv(gym.Env[ObsDict, np.int64]):
    metadata = {"render_modes": ["ansi"]}  # noqa: RUF012 - gymnasium convention

    def __init__(self, world: GridWorld, render_mode: str | None = None) -> None:
        if render_mode not in (None, "ansi"):
            raise ValueError("render_mode must be None or 'ansi'")
        self._world = world
        self.render_mode = render_mode
        h, w = world.config.height, world.config.width
        self.action_space = spaces.Discrete(len(Action))
        # gymnasium types spaces.Dict by element type, not by the dict it samples
        self.observation_space = spaces.Dict(  # type: ignore[assignment]
            {
                "agent": spaces.Box(0, max(h, w) - 1, shape=(2,), dtype=np.int64),
                "goal": spaces.Box(-1, max(h, w) - 1, shape=(2,), dtype=np.int64),
                "has_key": spaces.Discrete(2),
                "grid": spaces.Box(FREE, GOAL, shape=(h, w), dtype=np.int8),
            }
        )

    def _encode(self, o: Observation) -> ObsDict:
        grid = np.zeros((o.height, o.width), dtype=np.int8)
        for value, cells in ((WALL, o.walls), (DOOR, o.doors), (KEY, o.keys)):
            for p in cells:
                grid[p.row, p.col] = value
        goal = (-1, -1) if o.goal is None else (o.goal.row, o.goal.col)
        if o.goal is not None:
            grid[o.goal.row, o.goal.col] = GOAL
        return {
            "agent": np.array([o.agent.row, o.agent.col], dtype=np.int64),
            "goal": np.array(goal, dtype=np.int64),
            "has_key": np.int64(o.has_key),  # type: ignore[dict-item]
            "grid": grid,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,  # noqa: ARG002 - gymnasium signature
    ) -> tuple[ObsDict, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is None:
            seed = int(self.np_random.integers(0, 2**31 - 1))
        return self._encode(self._world.reset(seed=seed)), {}

    def step(
        self, action: np.int64 | int
    ) -> tuple[ObsDict, SupportsFloat, bool, bool, dict[str, Any]]:
        result = self._world.step(Action(int(action)))
        info = dict(result.info)
        info["executed_action"] = int(info["executed_action"])
        return (
            self._encode(result.observation),
            result.reward,
            result.terminated,
            result.truncated,
            info,
        )

    def render(self) -> str | None:
        return self._world.render() if self.render_mode == "ansi" else None
