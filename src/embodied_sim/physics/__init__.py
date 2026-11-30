"""MuJoCo physics layer: model composition and a typed wrapper around ``MjModel``/``MjData``."""

from embodied_sim.physics.engine import PhysicsEngine
from embodied_sim.physics.mjcf import ModelError, compose_scene, model_path

__all__ = ["ModelError", "PhysicsEngine", "compose_scene", "model_path"]
