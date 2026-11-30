"""Measure parallel evaluation speedup (results are identical across worker counts).

    uv run python examples/parallel_speedup.py

The ``__main__`` guard is required: on macOS and Windows worker processes are *spawned* and
re-import this script.
"""

import functools
import time

from embodied_sim import ExplorerAgent, GridWorld, GridWorldConfig, evaluate


def main() -> None:
    cfg = GridWorldConfig(height=24, width=24, obstacle_density=0.25, view_radius=2, max_steps=3000)
    factory = functools.partial(GridWorld, cfg)
    seeds = list(range(200))
    reference = None
    baseline = 0.0
    for workers in (1, 4, 8):
        started = time.perf_counter()
        result = evaluate(factory, ExplorerAgent, seeds, workers=workers)
        elapsed = time.perf_counter() - started
        if reference is None:
            reference, baseline = result, elapsed
        same = "identical" if result == reference else "DIFFERENT"
        print(f"workers={workers}: {elapsed:5.1f}s  speedup {baseline / elapsed:4.1f}x  {same}")


if __name__ == "__main__":
    main()
