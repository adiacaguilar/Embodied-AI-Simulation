"""A seedable 2-D grid world with obstacles, optional slippery dynamics and a time limit."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from embodied_sim.core import Action, Observation, Position, StepResult
from embodied_sim.errors import EpisodeOverError, GenerationError, LayoutError

MAX_GENERATION_ATTEMPTS = 1_000


class GridWorldConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    height: int = Field(default=8, ge=2, le=256)
    width: int = Field(default=8, ge=2, le=256)
    obstacle_density: float = Field(default=0.2, ge=0.0, le=0.6)
    slip_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    max_steps: int = Field(default=200, ge=1, le=1_000_000)
    step_reward: float = -0.01
    collision_reward: float = -0.1
    goal_reward: float = 1.0

    @model_validator(mode="after")
    def _goal_dominates(self) -> GridWorldConfig:
        if self.goal_reward <= 0:
            raise ValueError("goal_reward must be positive")
        return self


def shortest_path(
    start: Position, goal: Position, walls: frozenset[Position], height: int, width: int
) -> list[Action] | None:
    """BFS over the 4-connected grid. Returns an optimal action sequence or None."""
    if start == goal:
        return []
    parents: dict[Position, tuple[Position, Action]] = {}
    frontier = deque([start])
    seen = {start}
    while frontier:
        current = frontier.popleft()
        for action in Action:
            nxt = current.moved(action)
            if nxt in seen or nxt in walls or not (0 <= nxt.row < height and 0 <= nxt.col < width):
                continue
            parents[nxt] = (current, action)
            if nxt == goal:
                path: list[Action] = []
                node = nxt
                while node != start:
                    node, act = parents[node]
                    path.append(act)
                return path[::-1]
            seen.add(nxt)
            frontier.append(nxt)
    return None


class GridWorld:
    """Implements :class:`~embodied_sim.core.Environment`.

    With ``slip_probability = p``, each action is replaced by a uniformly random *other*
    action with probability ``p``, modelling actuation noise. Hitting a wall or the boundary
    leaves the agent in place and yields ``collision_reward``.
    """

    def __init__(self, config: GridWorldConfig | None = None, layout: str | None = None) -> None:
        self.config = config or GridWorldConfig()
        self._layout = _parse_layout(layout) if layout is not None else None
        if self._layout is not None:
            h, w = self._layout[3], self._layout[4]
            self.config = self.config.model_copy(update={"height": h, "width": w})
        self._rng = random.Random()  # noqa: S311 - simulation randomness, not cryptography
        self._obs: Observation | None = None
        self._done = True

    # -- Environment protocol ------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Observation:
        self._rng = random.Random(seed)  # noqa: S311
        if self._layout is not None:
            start, goal, walls, h, w = self._layout
        else:
            start, goal, walls = self._generate()
            h, w = self.config.height, self.config.width
        self._obs = Observation(agent=start, goal=goal, walls=walls, height=h, width=w, step=0)
        self._done = False
        return self._obs

    def step(self, action: Action) -> StepResult:
        if self._obs is None or self._done:
            raise EpisodeOverError("call reset() before step(); the episode has ended")
        cfg, obs = self.config, self._obs
        executed = action
        if cfg.slip_probability and self._rng.random() < cfg.slip_probability:
            executed = self._rng.choice([a for a in Action if a is not action])
        target = obs.agent.moved(executed)
        blocked = target in obs.walls or not (
            0 <= target.row < obs.height and 0 <= target.col < obs.width
        )
        position = obs.agent if blocked else target
        reached = position == obs.goal
        reward = cfg.step_reward + (cfg.collision_reward if blocked else 0.0)
        if reached:
            reward += cfg.goal_reward
        step = obs.step + 1
        truncated = not reached and step >= cfg.max_steps
        self._obs = Observation(
            agent=position,
            goal=obs.goal,
            walls=obs.walls,
            height=obs.height,
            width=obs.width,
            step=step,
        )
        self._done = reached or truncated
        return StepResult(
            observation=self._obs,
            reward=reward,
            terminated=reached,
            truncated=truncated,
            info={
                "executed_action": executed,
                "slipped": executed is not action,
                "collided": blocked,
            },
        )

    # -- helpers -------------------------------------------------------------------------
    def render(self) -> str:
        if self._obs is None:
            raise EpisodeOverError("call reset() before render()")
        o = self._obs
        rows = []
        for r in range(o.height):
            row = []
            for c in range(o.width):
                p = Position(r, c)
                row.append(
                    "A" if p == o.agent else "G" if p == o.goal else "#" if p in o.walls else "."
                )
            rows.append("".join(row))
        return "\n".join(rows)

    def _generate(self) -> tuple[Position, Position, frozenset[Position]]:
        cfg = self.config
        cells = [Position(r, c) for r in range(cfg.height) for c in range(cfg.width)]
        n_walls = int(cfg.obstacle_density * len(cells))
        for _ in range(MAX_GENERATION_ATTEMPTS):
            start, goal = self._rng.sample(cells, 2)
            free = [p for p in cells if p not in (start, goal)]
            walls = frozenset(self._rng.sample(free, min(n_walls, len(free))))
            if shortest_path(start, goal, walls, cfg.height, cfg.width) is not None:
                return start, goal, walls
        raise GenerationError(
            f"no solvable {cfg.height}x{cfg.width} map at density {cfg.obstacle_density} "
            f"after {MAX_GENERATION_ATTEMPTS} attempts"
        )


def _parse_layout(layout: str) -> tuple[Position, Position, frozenset[Position], int, int]:
    """Parse an ASCII map: '#' wall, '.' free, 'S' start, 'G' goal. Must be rectangular."""
    rows = [line.strip() for line in layout.strip().splitlines() if line.strip()]
    if len(rows) < 2 or any(len(r) != len(rows[0]) for r in rows):  # noqa: PLR2004
        raise LayoutError("layout must have at least 2 rows and be rectangular")
    allowed = set("#.SG")
    starts: list[Position] = []
    goals: list[Position] = []
    walls: list[Position] = []
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            if ch not in allowed:
                raise LayoutError(f"invalid character {ch!r} at row {r}, col {c}")
            p = Position(r, c)
            {"S": starts, "G": goals, "#": walls}.get(ch, []).append(p)
    if len(starts) != 1 or len(goals) != 1:
        raise LayoutError("layout needs exactly one 'S' and one 'G'")
    wall_set = frozenset(walls)
    h, w = len(rows), len(rows[0])
    if shortest_path(starts[0], goals[0], wall_set, h, w) is None:
        raise LayoutError("goal is unreachable from start")
    return starts[0], goals[0], wall_set, h, w


def walls_from(positions: Iterable[tuple[int, int]]) -> frozenset[Position]:
    return frozenset(Position(r, c) for r, c in positions)
