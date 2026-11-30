# Embodied AI Simulation

[![CI](https://github.com/adiacaguilar/Embodied-AI-Simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/adiacaguilar/Embodied-AI-Simulation/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Deterministic, seedable simulation environments for embodied-agent experiments**, with a
Gymnasium-style contract, stochastic actuation, guaranteed-solvable procedural maps, baseline
agents and a reproducible evaluation harness.

> **Status: pre-alpha (v0.3.0).** A 2-D grid world with key/door tasks and partial observability,
> four baseline agents (including a memory-based explorer), a Gymnasium adapter and a
> deterministic, parallel rollout/evaluation harness are implemented and tested. Continuous control, physics and
> learning agents are not. See [Implementation status](#implementation-status).

## The engineering problem

Results from embodied-AI experiments are only meaningful when they can be reproduced and compared.
That requires:

- **Bit-for-bit reproducibility**: the same seed must produce the same map, noise, and trajectory.
- **Correct episode semantics**: *terminated* (reached a terminal state) and *truncated* (hit a time limit) must stay separate, or value estimates are biased.
- **Valid task distributions**: procedurally generated maps must actually be solvable, or "success rate" also measures the generator's bugs.
- **Honest baselines**: a learned agent should be compared against random, naive and optimal reference policies on identical seeds.

## Core capabilities

- `Environment` protocol: `reset(seed) -> Observation`, `step(action) -> StepResult(reward, terminated, truncated, info)`.
- `GridWorld`: obstacles, boundary/wall collisions with penalty, time limit, **slip probability** (actuation noise), ASCII layouts, procedural generation with BFS solvability check and a bounded retry budget.
- **Key/door tasks**: doors block until a key is collected; solvability and planning search over (position, has_key) states. Built-in `LAYOUTS` (`corridor`, `two_rooms`, `maze`).
- **Partial observability**: `view_radius` limits perception to a square window; the goal is hidden until seen.
- Baselines: `RandomAgent`, `GreedyAgent` (ignores walls), `PlannerAgent` (key-aware BFS, replans every step), `ExplorerAgent` (memory map + optimistic planning + frontier exploration).
- **Gymnasium adapter** (`gym` extra): `GridWorldGymEnv` passes `gymnasium.utils.env_checker.check_env`.
- `run_episode` / `evaluate`: seeded rollouts, full trajectories, success rate, mean reward/steps; `evaluate(..., workers=N)` runs seeds in a process pool with results **identical** to a serial run.
- CLI: `embodied-sim evaluate | render`.

## Implementation status

| Component | Status |
|---|---|
| Environment contract (terminated vs truncated) | ✅ Implemented, tested |
| GridWorld: dynamics, collisions, slip, time limit | ✅ Implemented, tested |
| Procedural maps with solvability guarantee | ✅ Implemented, tested over 200 seeds at 45% density |
| ASCII layouts with validation | ✅ Implemented, tested |
| Baseline agents + evaluation harness | ✅ Implemented, tested |
| CLI | ✅ Implemented, e2e-tested |
| Key/door tasks with key-aware solvability | ✅ Implemented, tested |
| Partial observability + memory-based explorer | ✅ Implemented, tested (100% success over 40 random maps at r=2) |
| Gymnasium adapter | ✅ Implemented, passes `check_env` |
| Continuous 2-D physics environment | ⏳ Planned |
| Parallel multi-seed evaluation (deterministic) | ✅ Implemented, tested (parallel == serial), measured |
| LLM-driven agents via Autonomous-Agent-Runtime | ⏳ Planned |

## Architecture

```mermaid
flowchart LR
    Seeds[seed list] --> EV[evaluate]
    EV --> RE[run_episode]
    RE -->|reset seed / step action| ENV[GridWorld]
    RE -->|act observation| AG[Agent]
    ENV -->|StepResult| RE
    RE --> ER[EpisodeResult<br/>trajectory, reward, success]
    ER --> SUM[EvaluationSummary]
```

Details: **[ARCHITECTURE.md](ARCHITECTURE.md)**.

## Technology stack

Python 3.12+ · Pydantic v2 (config validation) · stdlib only for simulation · Gymnasium + NumPy (optional `gym` extra) · uv · Ruff · mypy (strict) · pytest · GitHub Actions · CodeQL

## Installation

```bash
git clone https://github.com/adiacaguilar/Embodied-AI-Simulation.git
cd Embodied-AI-Simulation
uv sync
```

## Quick start

```bash
uv run embodied-sim render --seed 3
uv run embodied-sim evaluate --agent random --agent greedy --agent planner --episodes 100 --slip 0.1
uv run python examples/compare_agents.py
```

Output of `examples/compare_agents.py` (100 seeds, 10×10, 25% obstacles; Python 3.12):

| slip | agent | success | mean steps |
|---|---|---|---|
| 0.0 | random | 43% | 144.1 |
| 0.0 | greedy | 24% | 153.1 |
| 0.0 | planner | 100% | 7.7 |
| 0.2 | random | 51% | 137.2 |
| 0.2 | greedy | 59% | 101.5 |
| 0.2 | planner | 100% | 10.6 |

Two things stand out. Without noise, the greedy agent does *worse* than random, because it
deterministically pins itself against walls. Noise knocks it loose. The replanning agent stays at 100%
under noise at the cost of ~38% more steps. These figures come from a deterministic, seeded run; they
describe this toy environment and are not a benchmark claim.

### Partial observability

`uv run python examples/partial_observability.py` (measured on Python 3.12; seeded, deterministic):

| Perception | Explorer success | Mean steps (12×12, 25% obstacles, 100 seeds) |
|---|---|---|
| full | 100% | 8.9 |
| radius 4 | 100% | 10.9 |
| radius 2 | 100% | 18.3 |
| radius 1 | 100% | 33.3 |

On the key/door `two_rooms` layout the optimal path is 8 steps. The explorer takes 8 at radius 2
and 18 at radius 1, because it has to search for the key before it can open the door.

### Parallel evaluation

```bash
uv run embodied-sim evaluate --agent explorer --episodes 200 --view-radius 2 --workers 8
uv run python examples/parallel_speedup.py
```

Because every episode reseeds its own environment and agent (ADR 0001), splitting seeds across
processes cannot change the results. A test compares the parallel and serial outputs object by object.
Measured on an 18-core machine (200 episodes, 24×24 maps, explorer at radius 2): 1 worker 7.7s,
4 workers 2.2s (3.5×), 8 workers 1.5s (5.2×). Cutting seeds into small chunks matters, because
episode lengths vary widely: one contiguous chunk per worker reached only 2.2×. Scripts that use
`workers > 1` need an `if __name__ == "__main__":` guard, because on macOS and Windows worker
processes are *spawned* and re-import the script.

## Runnable example

```python
from embodied_sim import Action, GridWorld, GridWorldConfig, PlannerAgent, run_episode

layout = """
S..#....
.#.#.##.
.#...#..
.####.#.
......#G
"""
env = GridWorld(GridWorldConfig(max_steps=50), layout=layout)
obs = env.reset(seed=0)
first = env.step(Action.DOWN)
assert first.observation.agent.row == 1 and not first.done

result = run_episode(env, PlannerAgent(), seed=0)
assert result.success and not result.truncated
assert result.steps == 15  # BFS-optimal
assert run_episode(env, PlannerAgent(), seed=0) == result  # reproducible
```

## Testing

```bash
uv run pytest --cov
```

Tests cover collision and boundary semantics, terminated vs truncated (including reaching the goal
on the final allowed step), the slip model at p=0 and p=1, map solvability across 200 seeds, BFS
optimality against the planner over 30 maps, reproducibility under noise, and the baseline ordering.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). CI: format, lint, strict typing, tests (3.12/3.13), wheel
smoke test, pip-audit, dependency review, CodeQL.

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## Known limitations

- Discrete 4-connected grid only; no continuous state, physics or sensors.
- Partial observability is a square window with no occlusion: walls don't block line of sight.
- One key opens every door; keys are not consumed.
- Pure Python; fine for experimentation and tests, not for large-scale RL training throughput.
- Exact numbers depend on Python's `random` algorithms. Results are reproducible on a given Python version, and tests assert orderings rather than exact values.

## Part of a portfolio

One of five independently usable projects (see the [profile README](https://github.com/adiacaguilar)).
Planned: drive environments with **Autonomous-Agent-Runtime** agents and score runs with
**AI-Safety-Reliability-Framework**.

## Contributing & license

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Apache License 2.0.
