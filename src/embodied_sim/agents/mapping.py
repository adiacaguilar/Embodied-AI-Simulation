"""Occupancy-grid memory and grid path planning for mobile agents.

The map is built only from what the agent perceives (range scans at its localised pose); it
never reads the simulator's geometry. Cells hold log-odds of occupancy: rays lower the cells
they pass through and raise the cell they end in, so a door that opens is eventually cleared.
"""

from __future__ import annotations

import heapq
import math

import numpy as np
from numpy.typing import NDArray

from embodied_sim.robots.interfaces import Pose2D, RangeScan

Cell = tuple[int, int]

L_FREE = -0.4
L_OCCUPIED = 0.85
L_MIN, L_MAX = -2.0, 3.5
OCCUPIED_THRESHOLD = 0.6


class OccupancyGrid:
    """Square log-odds grid centred on the world origin."""

    def __init__(self, size: float = 24.0, resolution: float = 0.2) -> None:
        if size <= 0 or resolution <= 0:
            raise ValueError("size and resolution must be positive")
        self.resolution = resolution
        self.cells = math.ceil(size / resolution)
        self.origin = -self.cells * resolution / 2.0
        self.log_odds: NDArray[np.float64] = np.zeros((self.cells, self.cells))
        self.observed: NDArray[np.bool_] = np.zeros((self.cells, self.cells), dtype=bool)

    def to_cell(self, x: float, y: float) -> Cell:
        return (
            math.floor((x - self.origin) / self.resolution),
            math.floor((y - self.origin) / self.resolution),
        )

    def to_world(self, cell: Cell) -> tuple[float, float]:
        return (
            self.origin + (cell[0] + 0.5) * self.resolution,
            self.origin + (cell[1] + 0.5) * self.resolution,
        )

    def inside(self, cell: Cell) -> bool:
        return 0 <= cell[0] < self.cells and 0 <= cell[1] < self.cells

    def integrate(self, pose: Pose2D, scan: RangeScan) -> None:
        """Update the map with one scan taken at ``pose``."""
        step = self.resolution / 2.0
        for angle, rng in zip(scan.angles, scan.ranges, strict=True):
            heading = pose.yaw + angle
            c, s = math.cos(heading), math.sin(heading)
            hit = rng < scan.max_range * 0.98
            n = max(1, int(rng / step))
            free: set[Cell] = set()
            for k in range(n):
                d = k * step
                free.add(self.to_cell(pose.x + c * d, pose.y + s * d))
            end = self.to_cell(pose.x + c * rng, pose.y + s * rng)
            if hit:
                free.discard(end)
            for cell in free:
                if self.inside(cell):
                    self.log_odds[cell] = max(L_MIN, self.log_odds[cell] + L_FREE)
                    self.observed[cell] = True
            if hit and self.inside(end):
                self.log_odds[end] = min(L_MAX, self.log_odds[end] + L_OCCUPIED)
                self.observed[end] = True

    def occupied(self) -> NDArray[np.bool_]:
        return self.log_odds > OCCUPIED_THRESHOLD

    def forget(self, factor: float = 0.5) -> None:
        """Shrink evidence of occupancy (used when planning fails: maybe a door opened)."""
        self.log_odds = np.where(self.log_odds > 0, self.log_odds * factor, self.log_odds)

    def occupied_cells_world(self) -> list[tuple[float, float]]:
        xs, ys = np.nonzero(self.occupied())
        return [self.to_world((int(i), int(j))) for i, j in zip(xs, ys, strict=True)]

    def known_fraction(self) -> float:
        return float(self.observed.mean())


def dilate(mask: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    """Binary dilation with a square-ish disc of ``radius`` cells (no SciPy needed)."""
    out = mask.copy()
    n, m = mask.shape
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius or (dx == 0 and dy == 0):
                continue
            src = mask[max(0, -dx) : n - max(0, dx), max(0, -dy) : m - max(0, dy)]
            out[max(0, dx) : n - max(0, -dx), max(0, dy) : m - max(0, -dy)] |= src
    return out


_NEIGHBOURS = [
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2)),
    (1, -1, math.sqrt(2)),
    (-1, 1, math.sqrt(2)),
    (-1, -1, math.sqrt(2)),
]


def astar(
    blocked: NDArray[np.bool_],
    start: Cell,
    goal: Cell,
    *,
    cost: NDArray[np.float64] | None = None,
    max_expansions: int = 60_000,
) -> list[Cell] | None:
    """8-connected A* with an octile heuristic. ``cost`` adds a per-cell traversal penalty.

    The start cell is allowed even if blocked (the robot may be inside an inflated margin).
    Diagonal moves may not cut blocked corners. Returns the cell path including both ends.
    """
    n, m = blocked.shape

    def ok(c: Cell) -> bool:
        return 0 <= c[0] < n and 0 <= c[1] < m and not blocked[c]

    if not ok(goal):
        return None

    def h(c: Cell) -> float:
        dx, dy = abs(c[0] - goal[0]), abs(c[1] - goal[1])
        return max(dx, dy) + (math.sqrt(2) - 1) * min(dx, dy)

    g: dict[Cell, float] = {start: 0.0}
    parent: dict[Cell, Cell] = {}
    frontier: list[tuple[float, float, Cell]] = [(h(start), 0.0, start)]
    expansions = 0
    while frontier:
        _, gc, cur = heapq.heappop(frontier)
        if cur == goal:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        if gc > g.get(cur, math.inf):
            continue
        expansions += 1
        if expansions > max_expansions:
            return None
        for dx, dy, step in _NEIGHBOURS:
            nxt = (cur[0] + dx, cur[1] + dy)
            if not ok(nxt):
                continue
            if dx and dy and (not ok((cur[0] + dx, cur[1])) or not ok((cur[0], cur[1] + dy))):
                continue
            ng = gc + step * (1.0 + (float(cost[nxt]) if cost is not None else 0.0))
            if ng < g.get(nxt, math.inf):
                g[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(frontier, (ng + h(nxt), ng, nxt))
    return None
