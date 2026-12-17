"""B2: point-to-point navigation in the MuJoCo 3-D lab, and B3: robustness to localisation error.

Every (environment, agent) cell runs the same seeds. Episodes are fingerprinted (SHA-256 of
their outcome and trajectory) so a re-run can be compared episode by episode, and one cell is
re-run serially to confirm that parallel evaluation does not change any result.

    uv run python benchmarks/b2_lab_navigation.py            # B2 + B3, all cores
    uv run python benchmarks/b2_lab_navigation.py --only b2
"""

from __future__ import annotations

import argparse
import functools
import os
import statistics
import sys
import time
from collections.abc import Sequence

from _common import digest, environment_info, r, wilson, write_result

from embodied_sim.agents.mobile import MOBILE_AGENTS
from embodied_sim.environments.mujoco3d import LabConfig, LabEnvironment
from embodied_sim.evaluation.lab import LabEpisodeResult, evaluate_lab

SEEDS = list(range(30))
AGENTS = ("random", "reactive", "explorer")
POSE_NOISE = (0.0, 0.1, 0.25, 0.5)  # localisation error std [m]; 0.0 is the B2 default


def _cell(
    cfg: LabConfig, agent: str, workers: int
) -> tuple[dict[str, object], list[LabEpisodeResult]]:
    s, eps = evaluate_lab(
        functools.partial(LabEnvironment, cfg), MOBILE_AGENTS[agent], SEEDS, workers=workers
    )
    wins = sum(e.success for e in eps)
    lo, hi = wilson(wins, len(eps))
    row: dict[str, object] = {
        "agent": agent,
        "environment": cfg.environment,
        "episodes": len(eps),
        "successes": wins,
        "success_rate": r(s.success_rate),
        "success_ci95": [r(lo), r(hi)],
        "mean_time_on_success_s": r(s.mean_time_on_success, 2),
        "collisions_total": sum(e.collisions for e in eps),
        "collisions_per_episode": r(s.mean_collisions, 3),
        "episodes_with_collision": sum(e.collisions > 0 for e in eps),
        "mean_path_efficiency": r(s.mean_path_efficiency, 3),
        "median_final_goal_distance_m": r(statistics.median(e.final_goal_distance for e in eps), 2),
        "fingerprint": digest(
            [[e.seed, e.success, e.steps, e.collisions, e.trajectory] for e in eps]
        ),
    }
    return row, eps


def _sim_seconds(eps: Sequence[LabEpisodeResult]) -> float:
    return sum(e.sim_time for e in eps)


def run_b2(workers: int) -> None:
    rows, sim_s, wall_s = [], 0.0, 0.0
    for environment in ("facility", "open_arena"):
        cfg = LabConfig(environment=environment)
        for agent in AGENTS:
            t0 = time.perf_counter()
            row, eps = _cell(cfg, agent, workers)
            wall_s += time.perf_counter() - t0
            sim_s += _sim_seconds(eps)
            rows.append(row)
            print(
                f"B2 {environment:<10} {agent:<8} success={row['successes']}/{row['episodes']} "
                f"ci95={row['success_ci95']} coll/ep={row['collisions_per_episode']} "
                f"eff={row['mean_path_efficiency']}"
            )

    # Determinism: the explorer/facility cell again, serially, must match the parallel run.
    serial, _ = _cell(LabConfig(environment="facility"), "explorer", workers=1)
    parallel = next(x for x in rows if x["environment"] == "facility" and x["agent"] == "explorer")
    identical = serial == parallel
    print(f"B2 parallel ({workers} workers) == serial: {identical}")
    print(
        f"B2 simulated {sim_s:.0f} s of robot time in {wall_s:.0f} s wall clock "
        f"({workers} workers; not recorded, machine-dependent)"
    )
    write_result(
        "b2_lab_navigation",
        {
            "benchmark": "B2 MuJoCo lab navigation",
            "seeds": f"0..{len(SEEDS) - 1}",
            "config": LabConfig().model_dump(exclude={"environment"}),
            "environment": environment_info(),
            "parallel_equals_serial": identical,
            "results": rows,
        },
    )
    if not identical:
        raise SystemExit("parallel evaluation diverged from serial")


def run_b3(workers: int) -> None:
    rows = []
    for noise in POSE_NOISE:
        cfg = LabConfig(environment="facility", pose_noise_std=noise)
        for agent in ("reactive", "explorer"):
            row, _ = _cell(cfg, agent, workers)
            rows.append({"pose_noise_std_m": noise, **row})
            print(
                f"B3 noise={noise:<4} {agent:<8} success={row['successes']}/{row['episodes']} "
                f"coll/ep={row['collisions_per_episode']} t={row['mean_time_on_success_s']}"
            )
    write_result(
        "b3_localisation_robustness",
        {
            "benchmark": "B3 facility navigation vs localisation error",
            "seeds": f"0..{len(SEEDS) - 1}",
            "environment": environment_info(),
            "results": rows,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=("b2", "b3"))
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = p.parse_args(argv)
    if args.only in (None, "b2"):
        run_b2(args.workers)
    if args.only in (None, "b3"):
        run_b3(args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
