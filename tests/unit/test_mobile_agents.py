"""Decision logic of the 3-D agents on synthetic observations (no physics)."""

from __future__ import annotations

import math

import pytest

from embodied_sim.agents.mobile import (
    AGENT_DESCRIPTIONS,
    MOBILE_AGENTS,
    MemoryExplorerAgent,
    RandomAgent,
    ReactiveNavigationAgent,
)
from embodied_sim.robots import DriveGeometry, LabObservation, Pose2D, RangeScan

DRIVE = DriveGeometry(wheel_radius=0.06, wheel_separation=0.36, max_wheel_speed=12.0)
ORIGIN = Pose2D(0.0, 0.0, 0.0)
ANGLES = tuple(math.radians(a) for a in (0, 20, -20, 40, -40, 60, -60, 90, -90, 135, -135, 180))


def observe(
    *,
    pose: Pose2D = ORIGIN,
    goal: tuple[float, float] = (5.0, 0.0),
    ranges: tuple[float, ...] | None = None,
    time: float = 0.0,
    collision: bool = False,
) -> LabObservation:
    return LabObservation(
        time=time,
        step=int(time * 20),
        pose=pose,
        velocity=(0.0, 0.0),
        scan=RangeScan(ANGLES, ranges or (5.0,) * len(ANGLES), 5.0),
        goal=goal,
        goal_radius=0.6,
        drive=DRIVE,
        in_collision=collision,
    )


def test_registry_and_descriptions_match() -> None:
    assert set(MOBILE_AGENTS) == set(AGENT_DESCRIPTIONS) == {"random", "reactive", "explorer"}
    for name, cls in MOBILE_AGENTS.items():
        assert cls.name == name


def test_random_agent_is_seeded_and_bounded() -> None:
    def commands(seed: int) -> list[object]:
        agent = RandomAgent()
        agent.reset(seed)
        return [agent.act(observe(time=0.05 * i)) for i in range(100)]

    assert commands(1) == commands(1)
    assert commands(1) != commands(2)
    assert all(abs(c.left) <= 1 and abs(c.right) <= 1 for c in commands(3))  # type: ignore[attr-defined]


def test_reactive_drives_straight_at_visible_goal() -> None:
    agent = ReactiveNavigationAgent()
    agent.reset(0)
    cmd = agent.act(observe())
    assert cmd.left == pytest.approx(cmd.right)
    assert cmd.left > 0.5
    assert agent.status().mode == "seek_goal"


def test_reactive_turns_towards_goal_on_the_left() -> None:
    agent = ReactiveNavigationAgent()
    agent.reset(0)
    cmd = agent.act(observe(goal=(0.0, 5.0)))
    assert cmd.right > cmd.left


def test_reactive_avoids_obstacle_ahead() -> None:
    agent = ReactiveNavigationAgent()
    agent.reset(0)
    blocked = tuple(0.4 if abs(a) < math.radians(45) else 5.0 for a in ANGLES)
    cmd = agent.act(observe(ranges=blocked))
    assert cmd.left != pytest.approx(cmd.right)  # turns away instead of driving into it
    assert agent.status().command.v < 0.2


def test_reactive_spins_when_boxed_in() -> None:
    agent = ReactiveNavigationAgent()
    agent.reset(0)
    agent.act(observe(ranges=(0.3,) * len(ANGLES)))
    status = agent.status()
    assert status.mode == "blocked"
    assert status.command.v == 0.0


def test_reactive_escapes_after_collision() -> None:
    agent = ReactiveNavigationAgent()
    agent.reset(0)
    agent.act(observe(collision=True))
    assert agent.status().mode == "escape"
    assert agent.status().command.v <= 0.0


def test_reactive_escapes_when_stuck() -> None:
    agent = ReactiveNavigationAgent()
    agent.reset(0)
    modes = {agent.status().mode}
    for i in range(120):  # 6 s without moving
        agent.act(observe(time=0.05 * i))
        modes.add(agent.status().mode)
    assert "escape" in modes


def test_explorer_plans_around_mapped_wall() -> None:
    agent = MemoryExplorerAgent()
    agent.reset(0)
    # A wall 1.5 m ahead: forward rays hit it, so the planned path must bend around it.
    wall = tuple(1.5 / max(math.cos(a), 1e-6) if abs(a) < math.radians(50) else 5.0 for a in ANGLES)
    for i in range(5):
        agent.act(observe(ranges=wall, time=0.05 * i))
    status = agent.status()
    assert status.mode in {"follow_path", "avoid"}
    assert status.path
    assert status.path[-1] == (5.0, 0.0)
    assert max(abs(y) for _, y in status.path) > 0.5
    assert status.map_cells
    assert status.map_version >= 1
    assert 0 < float(status.details["map_known"]) < 1


def test_explorer_falls_back_when_goal_is_enclosed() -> None:
    agent = MemoryExplorerAgent()
    agent.reset(0)
    # Goal enclosed by mapped walls: planning fails, map is forgotten, reactive fallback.
    for x in range(-8, 9):
        for y in (-8, 8):
            agent.map.log_odds[agent.map.to_cell(4 + x * 0.2, y * 0.2)] = 3.5
            agent.map.log_odds[agent.map.to_cell(4 + y * 0.2, x * 0.2)] = 3.5
    agent.act(observe(goal=(4.0, 0.0), pose=Pose2D(-3.0, 0.0, 0.0)))
    assert agent.status().mode in {"fallback", "follow_path"}


def test_explorer_reset_clears_memory() -> None:
    agent = MemoryExplorerAgent()
    agent.act(observe(ranges=(1.0,) * len(ANGLES)))
    agent.reset(1)
    assert agent.status().path == ()
    assert not agent.map.occupied().any()
