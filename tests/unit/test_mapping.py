from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from embodied_sim.agents.mapping import OccupancyGrid, astar, dilate
from embodied_sim.robots import Pose2D, RangeScan


def test_cell_world_round_trip() -> None:
    grid = OccupancyGrid(size=10, resolution=0.5)
    cell = grid.to_cell(1.3, -2.2)
    x, y = grid.to_world(cell)
    assert abs(x - 1.3) <= 0.25
    assert abs(y + 2.2) <= 0.25
    assert grid.inside(cell)
    assert not grid.inside((-1, 0))


def test_integrate_marks_free_ray_and_occupied_endpoint() -> None:
    grid = OccupancyGrid(size=10, resolution=0.2)
    scan = RangeScan(angles=(0.0,), ranges=(2.0,), max_range=5.0)
    for _ in range(3):
        grid.integrate(Pose2D(0.0, 0.0, 0.0), scan)
    occupied = grid.occupied()
    assert occupied[grid.to_cell(2.0, 0.0)]
    assert not occupied[grid.to_cell(1.0, 0.0)]
    assert grid.log_odds[grid.to_cell(1.0, 0.0)] < 0
    assert grid.occupied_cells_world() == [grid.to_world(grid.to_cell(2.0, 0.0))]
    assert 0 < grid.known_fraction() < 1


def test_max_range_reading_marks_no_obstacle() -> None:
    grid = OccupancyGrid(size=10, resolution=0.2)
    grid.integrate(Pose2D(0.0, 0.0, math.pi / 2), RangeScan((0.0,), (5.0,), 5.0))
    assert not grid.occupied().any()


def test_forget_shrinks_only_occupancy_evidence() -> None:
    grid = OccupancyGrid(size=4, resolution=1.0)
    grid.log_odds[0, 0], grid.log_odds[1, 1] = 2.0, -1.0
    grid.forget(0.5)
    assert grid.log_odds[0, 0] == 1.0
    assert grid.log_odds[1, 1] == -1.0


def test_grid_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError, match="positive"):
        OccupancyGrid(size=0)


def test_dilate() -> None:
    mask = np.zeros((7, 7), dtype=bool)
    mask[3, 3] = True
    out = dilate(mask, 1)
    assert out.sum() == 5  # plus-shaped disc of radius 1
    assert dilate(mask, 2)[3, 5]
    assert not dilate(mask, 2)[5, 5]


def test_astar_finds_optimal_path_around_wall() -> None:
    blocked = np.zeros((10, 10), dtype=bool)
    blocked[5, 0:8] = True
    path = astar(blocked, (0, 0), (9, 0))
    assert path is not None
    assert path[0] == (0, 0)
    assert path[-1] == (9, 0)
    assert all(not blocked[c] for c in path)
    for a, b in itertools.pairwise(path):
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1


def test_astar_unreachable_and_blocked_goal() -> None:
    blocked = np.zeros((6, 6), dtype=bool)
    blocked[3, :] = True
    assert astar(blocked, (0, 0), (5, 5)) is None
    assert astar(blocked, (0, 0), (3, 3)) is None
    assert astar(np.zeros((50, 50), dtype=bool), (0, 0), (49, 49), max_expansions=5) is None


def test_astar_cost_steers_path() -> None:
    blocked = np.zeros((5, 9), dtype=bool)
    cost = np.zeros((5, 9))
    cost[2, 1:8] = 50.0
    path = astar(blocked, (2, 0), (2, 8), cost=cost)
    assert path is not None
    assert all(cost[c] == 0 for c in path)
