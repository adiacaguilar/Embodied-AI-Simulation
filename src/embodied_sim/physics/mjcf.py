"""MJCF model composition: merge a robot fragment into an environment model.

Composition is done on the XML tree (not with ``mujoco.MjSpec``) so it is stable across MuJoCo
releases and easy to inspect: ``compose_scene(...)`` returns a self-contained MJCF string.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from importlib import resources
from pathlib import Path

from embodied_sim.errors import SimulationError

#: Sections of the robot fragment appended to the environment model.
_MERGED_SECTIONS = ("default", "asset", "worldbody", "contact", "actuator", "sensor")


class ModelError(SimulationError):
    """A model file is missing or malformed."""


def model_path(kind: str, name: str) -> Path:
    """Path of a bundled model, e.g. ``model_path("robots", "diffbot")``."""
    root = resources.files("embodied_sim") / "models" / kind / f"{name}.xml"
    path = Path(str(root))
    if not path.is_file():
        raise ModelError(f"no bundled {kind} model named {name!r}")
    return path


def _parse(path: Path) -> ET.Element:
    try:
        root = ET.parse(path).getroot()  # noqa: S314 - trusted, package-bundled input
    except ET.ParseError as exc:
        raise ModelError(f"malformed MJCF in {path.name}: {exc}") from exc
    if root.tag != "mujoco":
        raise ModelError(f"{path.name}: root element must be <mujoco>")
    return root


def _section(root: ET.Element, tag: str) -> ET.Element:
    found = root.find(tag)
    if found is None:
        found = ET.SubElement(root, tag)
    return found


def compose_scene(
    environment: Path,
    robot: Path,
    *,
    chassis_mass: float | None = None,
    timestep: float | None = None,
) -> str:
    """Merge ``robot`` into ``environment`` and return the combined MJCF document.

    ``chassis_mass`` overrides the mass of the geom named ``robot_chassis``; ``timestep``
    overrides ``<option timestep>``.
    """
    env_root = _parse(environment)
    robot_root = _parse(robot)
    for tag in _MERGED_SECTIONS:
        src = robot_root.find(tag)
        if src is None:
            continue
        dst = _section(env_root, tag)
        for child in list(src):
            dst.append(child)
    if chassis_mass is not None:
        chassis = env_root.find(".//geom[@name='robot_chassis']")
        if chassis is None:
            raise ModelError("robot model has no geom named 'robot_chassis'")
        chassis.set("mass", repr(float(chassis_mass)))
    if timestep is not None:
        _section(env_root, "option").set("timestep", repr(float(timestep)))
    env_root.set("model", f"{env_root.get('model', 'scene')}+{robot_root.get('model', 'robot')}")
    return ET.tostring(env_root, encoding="unicode")
