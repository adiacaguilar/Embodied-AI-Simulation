"""B1: GridWorld baselines under actuation noise and limited perception.

Pure Python and seeded, so the committed results must reproduce exactly on the same Python
minor version.

    uv run python benchmarks/b1_gridworld_baselines.py
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Sequence

from _common import environment_info, mcnemar_exact, r, wilson, write_result

from embodied_sim import (
    LAYOUTS,
    ExplorerAgent,
    GreedyAgent,
    GridWorld,
    GridWorldConfig,
    PlannerAgent,
    RandomAgent,
    evaluate,
)
from embodied_sim.rollout import EpisodeResult, EvaluationSummary

SEEDS = list(range(200))


def _row(summary: EvaluationSummary, episodes: Sequence[EpisodeResult]) -> dict[str, object]:
    wins = sum(e.success for e in episodes)
    lo, hi = wilson(wins, len(episodes))
    return {
        "agent": summary.agent,
        "episodes": len(episodes),
        "successes": wins,
        "success_rate": r(summary.success_rate),
        "success_ci95": [r(lo), r(hi)],
        "mean_steps": r(summary.mean_steps, 2),
        "mean_steps_on_success": r(summary.mean_steps_on_success, 2),
    }


def main() -> int:
    noise, paired = [], []
    for slip in (0.0, 0.1, 0.2, 0.3):
        cfg = GridWorldConfig(height=10, width=10, obstacle_density=0.25, slip_probability=slip)
        outcomes = {}
        for factory in (RandomAgent, GreedyAgent, PlannerAgent):
            s, eps = evaluate(functools.partial(GridWorld, cfg), factory, SEEDS)
            noise.append({"slip": slip, **_row(s, eps)})
            outcomes[s.agent] = [e.success for e in eps]
        # Same seeds, same maps: compare greedy and random map by map.
        only_greedy = sum(
            g and not x for g, x in zip(outcomes["greedy"], outcomes["random"], strict=True)
        )
        only_random = sum(
            x and not g for g, x in zip(outcomes["greedy"], outcomes["random"], strict=True)
        )
        paired.append(
            {
                "slip": slip,
                "comparison": "greedy vs random",
                "only_greedy_succeeds": only_greedy,
                "only_random_succeeds": only_random,
                "mcnemar_p": float(f"{mcnemar_exact(only_greedy, only_random):.3g}"),
            }
        )

    perception = []
    for radius in (None, 4, 2, 1):
        cfg = GridWorldConfig(
            height=12, width=12, obstacle_density=0.25, view_radius=radius, max_steps=1000
        )
        s, eps = evaluate(functools.partial(GridWorld, cfg), ExplorerAgent, SEEDS)
        perception.append({"view_radius": radius, **_row(s, eps)})

    key_door = []
    for name in sorted(LAYOUTS):
        optimal, _ = evaluate(functools.partial(GridWorld, layout=LAYOUTS[name]), PlannerAgent, [0])
        row: dict[str, object] = {"layout": name, "optimal_steps": optimal.mean_steps}
        for radius in (2, 1):
            cfg = GridWorldConfig(view_radius=radius, max_steps=1000)
            s, _ = evaluate(
                functools.partial(GridWorld, cfg, layout=LAYOUTS[name]), ExplorerAgent, [0]
            )
            row[f"explorer_steps_r{radius}"] = s.mean_steps
        key_door.append(row)

    path = write_result(
        "b1_gridworld_baselines",
        {
            "benchmark": "B1 GridWorld baselines",
            "seeds": f"0..{len(SEEDS) - 1}",
            "environment": {"python": environment_info()["python"]},
            "actuation_noise": noise,
            "greedy_vs_random_paired": paired,
            "perception": perception,
            "key_door": key_door,
        },
    )
    for row in noise:
        print(
            f"slip={row['slip']:<4} {row['agent']:<8} success={row['success_rate']:.3f} "
            f"ci95={row['success_ci95']} steps={row['mean_steps']}"
        )
    for row in paired:
        print(
            f"slip={row['slip']:<4} greedy vs random (paired): {row['only_greedy_succeeds']} vs "
            f"{row['only_random_succeeds']} maps, McNemar p={row['mcnemar_p']}"
        )
    for row in perception:
        print(
            f"view_radius={row['view_radius']!s:<5} success={row['success_rate']:.3f} "
            f"steps={row['mean_steps']}"
        )
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
