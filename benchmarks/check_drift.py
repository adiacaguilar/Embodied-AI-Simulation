"""Compare freshly generated benchmark results against the committed ones.

    uv run python benchmarks/check_drift.py EXPECTED_DIR ACTUAL_DIR

* B1 (pure Python, seeded): every value must match exactly.
* B2/B3 (MuJoCo): MuJoCo is deterministic for a given build and CPU architecture, but not
  guaranteed across them (see README, Known limitations). Episode fingerprints are compared and
  reported; the gate itself allows a run to differ by at most one success per 30-episode cell,
  0.5 collisions per episode and 5% in mean time / path efficiency. Anything larger is drift.

Exit status 1 on drift, so CI fails.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

EXACT = ("b1_gridworld_baselines",)
TOLERANT = ("b2_lab_navigation", "b3_localisation_robustness")
IGNORED_KEYS = {"environment"}  # interpreter/platform info, informational only


def _load(d: pathlib.Path, name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((d / f"{name}.json").read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if k not in IGNORED_KEYS}


def _close(a: float | None, b: float | None, *, rel: float = 0.0, abs_: float = 0.0) -> bool:
    if a is None or b is None:
        return a is b
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def _check_row(exp: dict[str, Any], act: dict[str, Any]) -> list[str]:
    problems = []
    key = f"{exp.get('environment')}/{exp['agent']}/noise={exp.get('pose_noise_std_m', 0.0)}"
    if abs(exp["successes"] - act["successes"]) > 1:
        problems.append(f"{key}: successes {exp['successes']} -> {act['successes']}")
    if not _close(exp["collisions_per_episode"], act["collisions_per_episode"], abs_=0.5):
        problems.append(
            f"{key}: collisions/ep {exp['collisions_per_episode']} -> "
            f"{act['collisions_per_episode']}"
        )
    for field in ("mean_time_on_success_s", "mean_path_efficiency"):
        if not _close(exp[field], act[field], rel=0.05):
            problems.append(f"{key}: {field} {exp[field]} -> {act[field]}")
    return problems


def main(argv: list[str]) -> int:
    expected_dir, actual_dir = (pathlib.Path(a) for a in argv)
    problems: list[str] = []
    for name in EXACT:
        if _load(expected_dir, name) != _load(actual_dir, name):
            problems.append(f"{name}: results differ from the committed ones (exact check)")
        else:
            print(f"{name}: identical")
    for name in TOLERANT:
        exp, act = _load(expected_dir, name), _load(actual_dir, name)
        if exp.get("parallel_equals_serial") is False or act.get("parallel_equals_serial") is False:
            problems.append(f"{name}: parallel evaluation diverged from serial")
        pairs = list(zip(exp["results"], act["results"], strict=True))
        same = sum(e["fingerprint"] == a["fingerprint"] for e, a in pairs)
        print(f"{name}: {same}/{len(pairs)} cells bit-identical to the committed run")
        for e, a in pairs:
            problems.extend(_check_row(e, a))
    for p in problems:
        print(f"DRIFT: {p}")
    if problems:
        return 1
    print("no drift")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
