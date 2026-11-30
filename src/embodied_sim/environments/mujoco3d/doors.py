"""Facility door controller: motorised sliding doors open when the robot approaches.

Doors are discovered by convention (see ``facility.xml``): body ``door_<id>`` with slide joint
``door_<id>_slide`` and position actuator ``door_<id>_motor`` whose ctrlrange maximum is the
open position. Doors are part of the environment, not the agent: agents cannot command them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from embodied_sim.physics.engine import PhysicsEngine


@dataclass(frozen=True, slots=True)
class DoorState:
    name: str
    opening: float  # 0 = closed, 1 = fully open
    commanded_open: bool


@dataclass(frozen=True, slots=True)
class _Door:
    name: str
    joint: str
    actuator: int
    travel: float
    x: float
    y: float


class DoorController:
    def __init__(self, engine: PhysicsEngine, trigger_radius: float) -> None:
        self._engine = engine
        self.trigger_radius = trigger_radius
        self._doors: list[_Door] = []
        for name in engine.names("body"):
            if not name.startswith("door_"):
                continue
            body = engine.body_id(name)
            actuator = engine.actuator_id(f"{name}_motor")
            x, y = (float(v) for v in engine.model.body_pos[body][:2])
            travel = engine.ctrl_range(actuator)[1]
            self._doors.append(_Door(name, f"{name}_slide", actuator, travel, x, y))
        self._open = [False] * len(self._doors)

    def __len__(self) -> int:
        return len(self._doors)

    def reset(self) -> None:
        self._open = [False] * len(self._doors)
        for door in self._doors:
            self._engine.set_ctrl(door.actuator, 0.0)

    def update(self, x: float, y: float) -> None:
        """Open doors within the trigger radius of (x, y); close the others."""
        for i, door in enumerate(self._doors):
            near = math.hypot(x - door.x, y - door.y) <= self.trigger_radius
            self._open[i] = near
            self._engine.set_ctrl(door.actuator, door.travel if near else 0.0)

    def states(self) -> list[DoorState]:
        return [
            DoorState(
                name=d.name,
                opening=max(0.0, min(1.0, self._engine.joint_qpos(d.joint) / d.travel)),
                commanded_open=o,
            )
            for d, o in zip(self._doors, self._open, strict=True)
        ]
