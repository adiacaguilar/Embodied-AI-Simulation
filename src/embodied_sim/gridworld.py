"""A seedable 2-D grid world with obstacles, keys/doors, slip noise, partial observability
and a time limit."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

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
    view_radius: int | None = Field(default=None, ge=1, le=64)
    step_reward: float = -0.01
    collision_reward: float = -0.1
    goal_reward: float = 1.0
    key_reward: float = 0.0

    @model_validator(mode="after")
    def _goal_dominates(self) -> GridWorldConfig:
        if self.goal_reward <= 0:
            raise ValueError("goal_reward must be positive")
        return self


def _in_bounds(p: Position, height: int, width: int) -> bool:
    return 0 <= p.row < height and 0 <= p.col < width


def shortest_path(
    start: Position,
    goal: Position,
    walls: frozenset[Position],
    height: int,
    width: int,
    *,
    doors: frozenset[Position] = frozenset(),
    keys: frozenset[Position] = frozenset(),
    has_key: bool = False,
) -> list[Action] | None:
    """BFS over (position, has_key) states. Doors are passable only while holding a key;
    stepping on a key cell picks it up. Returns an optimal action sequence or None."""
    if start == goal:
        return []
    origin = (start, has_key or start in keys)
    parents: dict[tuple[Position, bool], tuple[tuple[Position, bool], Action]] = {}
    frontier = deque([origin])
    seen = {origin}
    while frontier:
        state = frontier.popleft()
        pos, holding = state
        for action in Action:
            nxt = pos.moved(action)
            if nxt in walls or not _in_bounds(nxt, height, width):
                continue
            if nxt in doors and not holding:
                continue
            nstate = (nxt, holding or nxt in keys)
            if nstate in seen:
                continue
            parents[nstate] = (state, action)
            if nxt == goal:
                path: list[Action] = []
                node = nstate
                while node != origin:
                    node, act = parents[node]
                    path.append(act)
                return path[::-1]
            seen.add(nstate)
            frontier.append(nstate)
    return None


@dataclass(frozen=True, slots=True)
class _World:
    start: Position
    goal: Position
    walls: frozenset[Position]
    doors: frozenset[Position]
    keys: frozenset[Position]
    height: int
    width: int


class GridWorld:
    """Implements :class:`~embodied_sim.core.Environment`.

    With ``slip_probability = p``, each action is replaced by a uniformly random *other*
    action with probability ``p`` (actuation noise). Walls, the boundary, and doors without a
    key block movement and yield ``collision_reward``. Stepping on a key picks it up; one key
    opens every door.
    """

    def __init__(self, config: GridWorldConfig | None = None, layout: str | None = None) -> None:
        self.config = config or GridWorldConfig()
        self._layout = _parse_layout(layout) if layout is not None else None
        if self._layout is not None:
            self.config = self.config.model_copy(
                update={"height": self._layout.height, "width": self._layout.width}
            )
        self._rng = random.Random()  # noqa: S311 - simulation randomness, not cryptography
        self._world: _World | None = None
        self._agent = Position(0, 0)
        self._keys: frozenset[Position] = frozenset()
        self._has_key = False
        self._step = 0
        self._done = True

    # -- Environment protocol ------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Observation:
        self._rng = random.Random(seed)  # noqa: S311
        self._world = self._layout if self._layout is not None else self._generate()
        self._agent = self._world.start
        self._keys = self._world.keys
        self._has_key = False
        self._step = 0
        self._done = False
        return self._observe()

    def step(self, action: Action) -> StepResult:
        if self._world is None or self._done:
            raise EpisodeOverError("call reset() before step(); the episode has ended")
        cfg, w = self.config, self._world
        executed = action
        if cfg.slip_probability and self._rng.random() < cfg.slip_probability:
            executed = self._rng.choice([a for a in Action if a is not action])
        target = self._agent.moved(executed)
        blocked = (
            target in w.walls
            or not _in_bounds(target, w.height, w.width)
            or (target in w.doors and not self._has_key)
        )
        if not blocked:
            self._agent = target
        reward = cfg.step_reward + (cfg.collision_reward if blocked else 0.0)
        picked = self._agent in self._keys
        if picked:
            self._keys = self._keys - {self._agent}
            self._has_key = True
            reward += cfg.key_reward
        reached = self._agent == w.goal
        if reached:
            reward += cfg.goal_reward
        self._step += 1
        truncated = not reached and self._step >= cfg.max_steps
        self._done = reached or truncated
        return StepResult(
            observation=self._observe(),
            reward=reward,
            terminated=reached,
            truncated=truncated,
            info={
                "executed_action": executed,
                "slipped": executed is not action,
                "collided": blocked,
                "picked_key": picked,
            },
        )

    # -- helpers -------------------------------------------------------------------------
    def _observe(self) -> Observation:
        w = self._world
        assert w is not None  # noqa: S101 - internal invariant: only called after reset
        radius = self.config.view_radius
        if radius is None:
            return Observation(
                agent=self._agent,
                goal=w.goal,
                walls=w.walls,
                height=w.height,
                width=w.width,
                step=self._step,
                doors=w.doors,
                keys=self._keys,
                has_key=self._has_key,
            )
        a = self._agent
        visible = frozenset(
            Position(r, c)
            for r in range(max(0, a.row - radius), min(w.height, a.row + radius + 1))
            for c in range(max(0, a.col - radius), min(w.width, a.col + radius + 1))
        )
        return Observation(
            agent=a,
            goal=w.goal if w.goal in visible else None,
            walls=w.walls & visible,
            height=w.height,
            width=w.width,
            step=self._step,
            doors=w.doors & visible,
            keys=self._keys & visible,
            has_key=self._has_key,
            visible=visible,
        )

    def render(self) -> str:
        if self._world is None:
            raise EpisodeOverError("call reset() before render()")
        w = self._world
        rows = []
        for r in range(w.height):
            row = []
            for c in range(w.width):
                p = Position(r, c)
                if p == self._agent:
                    ch = "A"
                elif p == w.goal:
                    ch = "G"
                elif p in w.walls:
                    ch = "#"
                elif p in w.doors:
                    ch = "D"
                elif p in self._keys:
                    ch = "K"
                else:
                    ch = "."
                row.append(ch)
            rows.append("".join(row))
        return "\n".join(rows)

    def _generate(self) -> _World:
        cfg = self.config
        cells = [Position(r, c) for r in range(cfg.height) for c in range(cfg.width)]
        n_walls = int(cfg.obstacle_density * len(cells))
        for _ in range(MAX_GENERATION_ATTEMPTS):
            start, goal = self._rng.sample(cells, 2)
            free = [p for p in cells if p not in (start, goal)]
            walls = frozenset(self._rng.sample(free, min(n_walls, len(free))))
            if shortest_path(start, goal, walls, cfg.height, cfg.width) is not None:
                return _World(start, goal, walls, frozenset(), frozenset(), cfg.height, cfg.width)
        raise GenerationError(
            f"no solvable {cfg.height}x{cfg.width} map at density {cfg.obstacle_density} "
            f"after {MAX_GENERATION_ATTEMPTS} attempts"
        )


def _parse_layout(layout: str) -> _World:
    """Parse an ASCII map: '#' wall, '.' free, 'S' start, 'G' goal, 'K' key, 'D' door."""
    rows = [line.strip() for line in layout.strip().splitlines() if line.strip()]
    if len(rows) < 2 or any(len(r) != len(rows[0]) for r in rows):  # noqa: PLR2004
        raise LayoutError("layout must have at least 2 rows and be rectangular")
    cells: dict[str, list[Position]] = {ch: [] for ch in "SG#KD"}
    for r, line in enumerate(rows):
        for c, ch in enumerate(line):
            if ch not in "#.SGKD":
                raise LayoutError(f"invalid character {ch!r} at row {r}, col {c}")
            if ch != ".":
                cells[ch].append(Position(r, c))
    if len(cells["S"]) != 1 or len(cells["G"]) != 1:
        raise LayoutError("layout needs exactly one 'S' and one 'G'")
    if cells["D"] and not cells["K"]:
        raise LayoutError("layout has doors but no key")
    world = _World(
        start=cells["S"][0],
        goal=cells["G"][0],
        walls=frozenset(cells["#"]),
        doors=frozenset(cells["D"]),
        keys=frozenset(cells["K"]),
        height=len(rows),
        width=len(rows[0]),
    )
    path = shortest_path(
        world.start,
        world.goal,
        world.walls,
        world.height,
        world.width,
        doors=world.doors,
        keys=world.keys,
    )
    if path is None:
        raise LayoutError("goal is unreachable from start")
    return world


def walls_from(positions: Iterable[tuple[int, int]]) -> frozenset[Position]:
    return frozenset(Position(r, c) for r, c in positions)


LAYOUTS: dict[str, str] = {
    "corridor": """
        S.#
        ..#
        .G.
    """,
    "two_rooms": """
        #########
        #S..#...#
        #...#...#
        #.K.D..G#
        #...#...#
        #########
    """,
    "maze": """
        S..#.....
        .#.#.###.
        .#...#...
        .#####.#.
        ...K#..#G
        ###.D.##.
    """,
}
