"""Shared helpers for the benchmark scripts (not part of the installed package)."""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import platform
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        raise ValueError("n must be positive")
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the discordant-pair counts."""
    n, k = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    tail: int = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2 * tail / float(1 << n))


def r(x: float | None, digits: int = 4) -> float | None:
    """Round for stable, diff-friendly JSON."""
    return None if x is None else round(x, digits)


def digest(obj: Any) -> str:
    """Short SHA-256 of a JSON-serialisable object (used to fingerprint trajectories)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def environment_info() -> dict[str, str]:
    info = {"python": platform.python_version(), "machine": platform.machine()}
    try:
        import mujoco  # noqa: PLC0415 - optional for GridWorld-only benchmarks

        info["mujoco"] = mujoco.__version__
    except ImportError:  # pragma: no cover
        pass
    return info


def write_result(name: str, payload: dict[str, Any]) -> pathlib.Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
