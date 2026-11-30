"""Collision monitoring from MuJoCo's contact list.

A *collision* is any contact between a robot geom and a geom that is neither part of the robot
nor in ``ignored_geoms`` (normally the floor, which the wheels and casters always touch).
Collisions are counted as events: a new event starts when contact begins after a contact-free
control step.
"""

from __future__ import annotations

from collections.abc import Iterable

from embodied_sim.physics.engine import PhysicsEngine


class CollisionMonitor:
    def __init__(
        self, engine: PhysicsEngine, robot_bodies: Iterable[int], ignored_geoms: Iterable[int]
    ) -> None:
        self._engine = engine
        self._robot = frozenset(robot_bodies)
        self._ignored = frozenset(ignored_geoms)
        self._geom_body = engine.model.geom_bodyid
        self._geom_names = engine.names("geom")
        self._body_names = engine.names("body")
        self.reset()

    def reset(self) -> None:
        self.in_contact = False
        self.count = 0
        self.last_contact: str | None = None
        self._touched = False

    def sample(self) -> None:
        """Inspect the current contacts; call after every physics step."""
        d = self._engine.data
        for i in range(int(d.ncon)):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            r1 = int(self._geom_body[g1]) in self._robot
            r2 = int(self._geom_body[g2]) in self._robot
            if r1 == r2:
                continue  # neither or both are robot geoms
            other = g2 if r1 else g1
            if other in self._ignored:
                continue
            self._touched = True
            self.last_contact = self._name(other)
            return

    def _name(self, geom: int) -> str:
        body = int(self._geom_body[geom])
        return self._geom_names[geom] or self._body_names[body] or f"geom_{geom}"

    def commit(self) -> bool:
        """Close a control step. Returns True if a *new* collision event started in it."""
        started = self._touched and not self.in_contact
        self.in_contact = self._touched
        self._touched = False
        if started:
            self.count += 1
        return started
