"""Thin, typed wrapper around a MuJoCo model and its simulation state.

All MuJoCo-specific index bookkeeping lives here so the rest of the package works with names.
MuJoCo is deterministic for identical inputs on the same build: ``reset`` followed by the same
control sequence reproduces the same trajectory bit for bit (pinned by tests).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from embodied_sim.physics.mjcf import ModelError, compose_scene

FloatArray = NDArray[np.float64]


class PhysicsEngine:
    """Owns one ``MjModel`` + ``MjData`` pair and exposes name-based accessors."""

    def __init__(self, xml: str) -> None:
        try:
            self.model: Any = mujoco.MjModel.from_xml_string(xml)
        except ValueError as exc:
            raise ModelError(f"MuJoCo rejected the model: {exc}") from exc
        self.data: Any = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    @classmethod
    def from_files(
        cls,
        environment: Path,
        robot: Path,
        *,
        chassis_mass: float | None = None,
        timestep: float | None = None,
    ) -> PhysicsEngine:
        return cls(compose_scene(environment, robot, chassis_mass=chassis_mass, timestep=timestep))

    # ----------------------------------------------------------------- lifecycle
    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def time(self) -> float:
        return float(self.data.time)

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    def forward(self) -> None:
        mujoco.mj_forward(self.model, self.data)

    def step(self, n: int = 1) -> None:
        mujoco.mj_step(self.model, self.data, nstep=n)

    # ------------------------------------------------------------------ lookups
    def _id(self, objtype: Any, name: str) -> int:
        idx = int(mujoco.mj_name2id(self.model, objtype, name))
        if idx < 0:
            raise ModelError(f"model has no {objtype.name.removeprefix('mjOBJ_').lower()} {name!r}")
        return idx

    def body_id(self, name: str) -> int:
        return self._id(mujoco.mjtObj.mjOBJ_BODY, name)

    def geom_id(self, name: str) -> int:
        return self._id(mujoco.mjtObj.mjOBJ_GEOM, name)

    def site_id(self, name: str) -> int:
        return self._id(mujoco.mjtObj.mjOBJ_SITE, name)

    def joint_id(self, name: str) -> int:
        return self._id(mujoco.mjtObj.mjOBJ_JOINT, name)

    def actuator_id(self, name: str) -> int:
        return self._id(mujoco.mjtObj.mjOBJ_ACTUATOR, name)

    def sensor_id(self, name: str) -> int:
        return self._id(mujoco.mjtObj.mjOBJ_SENSOR, name)

    def names(self, kind: str) -> list[str]:
        """All names of one object kind (``"body"``, ``"geom"``, ``"site"``, ...), in id order."""
        objtype = getattr(mujoco.mjtObj, f"mjOBJ_{kind.upper()}")
        count = int(getattr(self.model, f"n{kind}"))
        return [mujoco.mj_id2name(self.model, objtype, i) or "" for i in range(count)]

    # ------------------------------------------------------------------- state
    def sensor(self, name: str) -> FloatArray:
        i = self.sensor_id(name)
        adr, dim = int(self.model.sensor_adr[i]), int(self.model.sensor_dim[i])
        return np.array(self.data.sensordata[adr : adr + dim], dtype=np.float64)

    def body_position(self, body: int) -> FloatArray:
        return np.array(self.data.xpos[body], dtype=np.float64)

    def body_quaternion(self, body: int) -> FloatArray:
        """World orientation as (w, x, y, z)."""
        return np.array(self.data.xquat[body], dtype=np.float64)

    def set_free_joint(self, joint: int, position: FloatArray, quaternion: FloatArray) -> None:
        """Place a free-joint body (``joint`` is a joint id); that joint's velocities are zeroed."""
        if int(self.model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ModelError(f"joint {joint} is not a free joint")
        q, v = int(self.model.jnt_qposadr[joint]), int(self.model.jnt_dofadr[joint])
        self.data.qpos[q : q + 3] = position
        self.data.qpos[q + 3 : q + 7] = quaternion
        self.data.qvel[v : v + 6] = 0.0

    def free_joint_of(self, body: int) -> int | None:
        """Id of the free joint attached directly to ``body``, if any."""
        start, count = int(self.model.body_jntadr[body]), int(self.model.body_jntnum[body])
        for j in range(start, start + count):
            if int(self.model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                return j
        return None

    def joint_qpos(self, joint: str) -> float:
        return float(self.data.qpos[int(self.model.jnt_qposadr[self.joint_id(joint)])])

    def set_ctrl(self, actuator: int, value: float) -> None:
        self.data.ctrl[actuator] = value

    def ctrl_range(self, actuator: int) -> tuple[float, float]:
        lo, hi = self.model.actuator_ctrlrange[actuator]
        return float(lo), float(hi)
