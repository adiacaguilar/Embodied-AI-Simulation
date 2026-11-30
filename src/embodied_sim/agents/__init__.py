"""Agents.

* :mod:`embodied_sim.agents.grid` — discrete GridWorld baselines (re-exported here, unchanged API).
* :mod:`embodied_sim.agents.mobile` — continuous-control agents for the MuJoCo 3-D lab. Imported
  explicitly so ``import embodied_sim`` stays free of NumPy/MuJoCo.
"""

from embodied_sim.agents.grid import (
    AGENTS,
    Agent,
    ExplorerAgent,
    GreedyAgent,
    PlannerAgent,
    RandomAgent,
)

__all__ = ["AGENTS", "Agent", "ExplorerAgent", "GreedyAgent", "PlannerAgent", "RandomAgent"]
