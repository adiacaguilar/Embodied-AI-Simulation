"""How much does limited perception cost? Explorer success and path length by view radius.

uv run python examples/partial_observability.py
"""

import functools

from embodied_sim import LAYOUTS, ExplorerAgent, GridWorld, GridWorldConfig, PlannerAgent, evaluate

SEEDS = list(range(100))

print("random 12x12 maps, 25% obstacles, 100 seeds")
for radius in (None, 4, 2, 1):
    cfg = GridWorldConfig(
        height=12, width=12, obstacle_density=0.25, view_radius=radius, max_steps=1000
    )
    s, _ = evaluate(functools.partial(GridWorld, cfg), ExplorerAgent, SEEDS)
    label = "full" if radius is None else f"r={radius}"
    print(f"  {label:<5} success={s.success_rate:6.1%}  mean_steps={s.mean_steps:6.1f}")

print("\nkey/door layouts (optimal = full-information planner)")
for name in sorted(LAYOUTS):
    optimal, _ = evaluate(functools.partial(GridWorld, layout=LAYOUTS[name]), PlannerAgent, [0])
    row = [f"optimal={optimal.mean_steps:.0f}"]
    for radius in (2, 1):
        cfg = GridWorldConfig(view_radius=radius, max_steps=1000)
        s, _ = evaluate(functools.partial(GridWorld, cfg, layout=LAYOUTS[name]), ExplorerAgent, [0])
        row.append(f"r={radius}: {s.mean_steps:.0f}")
    print(f"  {name:<10} " + "  ".join(row))
