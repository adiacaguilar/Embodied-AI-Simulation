"""Proximity / distance sensing from MuJoCo ``rangefinder`` sensors.

MuJoCo casts each ray along its site's +z axis and reports the distance to the first geom hit
(ignoring the robot's own chassis body), or -1 for no hit. This layer adds what a real sensor
has: a maximum range and Gaussian measurement noise from a seeded generator.
"""

from __future__ import annotations

import math
import re

import mujoco
import numpy as np

from embodied_sim.physics.engine import PhysicsEngine
from embodied_sim.robots.interfaces import RangeScan

_SENSOR_NAME = re.compile(r"^range_\d+$")


class RangeSensorArray:
    def __init__(self, engine: PhysicsEngine, *, max_range: float, noise_std: float) -> None:
        if max_range <= 0 or noise_std < 0:
            raise ValueError("max_range must be > 0 and noise_std >= 0")
        self._engine = engine
        self.max_range = max_range
        self.noise_std = noise_std
        m = engine.model
        rangefinder = int(mujoco.mjtSensor.mjSENS_RANGEFINDER)
        names = [n for n in engine.names("sensor") if _SENSOR_NAME.match(n)]
        self.sensor_ids = [engine.sensor_id(n) for n in names]
        if not self.sensor_ids or any(
            int(m.sensor_type[i]) != rangefinder for i in self.sensor_ids
        ):
            raise ValueError("model must define rangefinder sensors named range_<n>")
        self._adr = np.array([int(m.sensor_adr[i]) for i in self.sensor_ids])
        sites = [int(m.sensor_objid[i]) for i in self.sensor_ids]
        self.angles = tuple(self._ray_angle(m.site_quat[s]) for s in sites)
        self.origin_height = float(m.site_pos[sites[0]][2])
        self._rng = np.random.default_rng()

    @staticmethod
    def _ray_angle(quat: np.ndarray) -> float:
        """Heading of the site's +z axis in its body frame."""
        w, x, y, z = map(float, quat)
        zx = 2.0 * (x * z + w * y)
        zy = 2.0 * (y * z - w * x)
        return math.atan2(zy, zx)

    def reset(self, seed: int | None) -> None:
        self._rng = np.random.default_rng(seed)

    def read(self) -> RangeScan:
        raw = np.asarray(self._engine.data.sensordata[self._adr], dtype=np.float64)
        ranges = np.where((raw < 0) | (raw > self.max_range), self.max_range, raw)
        if self.noise_std > 0:
            noise = self._rng.normal(0.0, self.noise_std, size=ranges.shape)
            hit = ranges < self.max_range
            ranges = np.where(hit, np.clip(ranges + noise, 0.0, self.max_range), ranges)
        return RangeScan(
            angles=self.angles,
            ranges=tuple(float(r) for r in ranges),
            max_range=self.max_range,
        )
