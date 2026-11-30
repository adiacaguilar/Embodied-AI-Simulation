"""Compare baseline agents on a fixed seed set, with and without actuation noise.

uv run python examples/compare_agents.py
"""

import functools

from embodied_sim import (
    GreedyAgent,
    GridWorld,
    GridWorldConfig,
    PlannerAgent,
    RandomAgent,
    evaluate,
)

SEEDS = list(range(100))

for slip in (0.0, 0.2):
    cfg = GridWorldConfig(height=10, width=10, obstacle_density=0.25, slip_probability=slip)
    print(f"\nslip_probability={slip}")
    for factory in (RandomAgent, GreedyAgent, PlannerAgent):
        s, _ = evaluate(functools.partial(GridWorld, cfg), factory, SEEDS)
        print(
            f"  {s.agent:<8} success={s.success_rate:6.1%}  mean_steps={s.mean_steps:6.1f}"
            f"  mean_reward={s.mean_reward:+.3f}"
        )
