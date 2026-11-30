"""Turn MuJoCo model/state into compact, renderer-agnostic descriptions for the web client."""

from embodied_sim.visualization.scene import GeomDescription, SceneDescription, describe_scene

__all__ = ["GeomDescription", "SceneDescription", "describe_scene"]
