"""Embodied AI Simulation: deterministic, seedable environments for agent experiments."""

import logging

from embodied_sim.agents import Agent, ExplorerAgent, GreedyAgent, PlannerAgent, RandomAgent
from embodied_sim.core import Action, Environment, Observation, Position, StepResult
from embodied_sim.errors import EpisodeOverError, GenerationError, LayoutError, SimulationError
from embodied_sim.gridworld import LAYOUTS, GridWorld, GridWorldConfig, shortest_path
from embodied_sim.rollout import EpisodeResult, EvaluationSummary, evaluate, run_episode

__version__ = "0.2.0"

# Library etiquette: emit nothing unless the host application configures logging.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "LAYOUTS",
    "Action",
    "Agent",
    "Environment",
    "EpisodeOverError",
    "EpisodeResult",
    "EvaluationSummary",
    "ExplorerAgent",
    "GenerationError",
    "GreedyAgent",
    "GridWorld",
    "GridWorldConfig",
    "LayoutError",
    "Observation",
    "PlannerAgent",
    "Position",
    "RandomAgent",
    "SimulationError",
    "StepResult",
    "__version__",
    "evaluate",
    "run_episode",
    "shortest_path",
]
