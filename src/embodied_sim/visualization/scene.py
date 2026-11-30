"""Static scene description extracted from the compiled MuJoCo model.

The browser renders exactly the geoms MuJoCo simulates (type, size, local pose, colour), grouped
by body. At runtime only body poses are streamed, so the 3-D view cannot drift from physics.
"""

from __future__ import annotations

from typing import Literal

import mujoco
from pydantic import BaseModel

from embodied_sim.environments.mujoco3d.env import LabEnvironment

GeomType = Literal["plane", "sphere", "capsule", "ellipsoid", "cylinder", "box", "other"]
GeomRole = Literal["floor", "static", "robot", "door", "movable", "target"]

_TYPES: dict[int, GeomType] = {
    int(mujoco.mjtGeom.mjGEOM_PLANE): "plane",
    int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
    int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
    int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
    int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
    int(mujoco.mjtGeom.mjGEOM_BOX): "box",
}


def _r(values: object, digits: int = 5) -> list[float]:
    return [round(float(v), digits) for v in values]  # type: ignore[attr-defined]


class GeomDescription(BaseModel):
    name: str
    body: int  # index into SceneDescription.bodies; 0 = world (static)
    type: GeomType
    size: list[float]  # MuJoCo convention: half-sizes / radius, half-length
    pos: list[float]  # local to body
    quat: list[float]  # local to body, (w, x, y, z)
    rgba: list[float]
    role: GeomRole


class TargetDescription(BaseModel):
    name: str
    x: float
    y: float
    radius: float


class SensorDescription(BaseModel):
    angles: list[float]
    origin_height: float  # sensor origin above the chassis centre [m]
    max_range: float


class SceneDescription(BaseModel):
    environment: str
    model_name: str
    bodies: list[str]
    geoms: list[GeomDescription]
    targets: list[TargetDescription]
    sensors: SensorDescription
    robot_body: int
    timestep: float
    control_dt: float
    bounds: list[float]  # [xmin, xmax, ymin, ymax] of the floor


def _role(env: LabEnvironment, geom_name: str, body: int, body_name: str) -> GeomRole:
    if geom_name == "floor":
        return "floor"
    if geom_name.startswith("target_"):
        return "target"
    if body in env.robot.body_ids:
        return "robot"
    if body_name.startswith("door_"):
        return "door"
    if body_name.startswith("movable_"):
        return "movable"
    return "static"


def describe_scene(env: LabEnvironment) -> SceneDescription:
    m = env.engine.model
    body_names = env.engine.names("body")
    geoms = []
    floor_size = (10.0, 10.0)
    for gid, name in enumerate(env.engine.names("geom")):
        body = int(m.geom_bodyid[gid])
        gtype = _TYPES.get(int(m.geom_type[gid]), "other")
        if name == "floor":
            floor_size = (float(m.geom_size[gid][0]), float(m.geom_size[gid][1]))
        geoms.append(
            GeomDescription(
                name=name or f"geom_{gid}",
                body=body,
                type=gtype,
                size=_r(m.geom_size[gid]),
                pos=_r(m.geom_pos[gid]),
                quat=_r(m.geom_quat[gid]),
                rgba=_r(m.geom_rgba[gid], 3),
                role=_role(env, name, body, body_names[body]),
            )
        )
    return SceneDescription(
        environment=env.config.environment,
        model_name=bytes(m.names).split(b"\0", 1)[0].decode(),
        bodies=[n or f"body_{i}" for i, n in enumerate(body_names)],
        geoms=geoms,
        targets=[
            TargetDescription(name=t.name, x=t.x, y=t.y, radius=t.radius) for t in env.targets
        ],
        sensors=SensorDescription(
            angles=[round(a, 5) for a in env.ranges.angles],
            origin_height=env.ranges.origin_height,
            max_range=env.ranges.max_range,
        ),
        robot_body=env.robot.body,
        timestep=env.config.timestep,
        control_dt=env.config.control_dt,
        bounds=[-floor_size[0], floor_size[0], -floor_size[1], floor_size[1]],
    )
