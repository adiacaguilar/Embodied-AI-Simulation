# Embodied AI Simulation

[![CI](https://github.com/adiacaguilar/Embodied-AI-Simulation/actions/workflows/ci.yml/badge.svg)](https://github.com/adiacaguilar/Embodied-AI-Simulation/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Deterministic, seedable simulation environments for embodied-agent experiments**: a discrete
GridWorld with a Gymnasium-style contract, and a **MuJoCo 3-D robotics lab** in which an
autonomous differential-drive robot navigates an indoor facility under real rigid-body dynamics,
visualised live in the browser.

> **Status: pre-alpha (v0.4.1).** GridWorld (key/door tasks, partial observability, four baseline
> agents, Gymnasium adapter, parallel evaluation) and the 3-D lab (MuJoCo physics, three agents,
> FastAPI/WebSocket backend, React + Three.js dashboard) are implemented and tested. Learning
> agents are not. See [Implementation status](#implementation-status).

![Embodied AI Lab dashboard: MuJoCo facility with the robot, sensor rays and planned path](docs/images/lab-dashboard.png)

## Measured results

Full methodology, tables and limitations: **[benchmarks/README.md](benchmarks/README.md)**. Every
number below comes from a seeded script in [`benchmarks/`](benchmarks/); CI re-runs all of them on
every push and fails if they drift from the committed results.

- **Memory and planning are what solve the indoor facility.** Over 30 seeded episodes under MuJoCo
  physics, the map-building explorer reaches the goal 30/30 times (95% CI 89–100%) with zero
  collisions; the memoryless reactive controller 17/30 (39–73%) with 1.3 collisions per episode;
  random 0/30. In the open arena both non-random agents reach 30/30.
- **The best agent is also the most fragile one.** Add Gaussian error to the position estimate and
  the explorer holds 30/30 up to σ = 0.25 m, then drops to 21/30 at σ = 0.5 m while collisions go
  from 0 to 13.4 per episode. The reactive agent does not move (16–17/30 at every level).
- **Reproducible to the bit.** Same seed, same trajectory: a 4-worker parallel evaluation equals
  the serial one field for field, including a SHA-256 fingerprint of all 30 trajectories.
- **Noise can help a bad policy.** In GridWorld (200 paired maps), a greedy agent is worse than
  random without noise (exact McNemar p = 0.006) and better with it (69% vs 47% at 30% slip),
  because noise knocks it off the walls it pins itself against.

![Terminal demo: one episode, a determinism check, a parallel evaluation and the localisation-noise result](demo/demo.svg)

The demo is real output, recorded with [`demo/demo.sh`](demo/demo.sh)
([asciinema cast](demo/demo.cast)).

## Quick start: the 3-D lab

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), Node.js 20+ (for the web UI).

```bash
git clone https://github.com/adiacaguilar/Embodied-AI-Simulation.git
cd Embodied-AI-Simulation
uv sync
uv run embodied-lab dev        # first run installs the web dependencies
```

Open **http://localhost:3000**. The facility loads and the memory-explorer robot starts driving
immediately. `dev` runs the backend on `127.0.0.1:8765` and the Vite dev server on `:3000`, which
proxies `/api` and `/ws` to it. Stop both with Ctrl+C.

Single-process alternative (serves the built UI and the API on one port):

```bash
npm --prefix web install && npm --prefix web run build
uv run embodied-lab serve      # http://localhost:3000
```

Headless:

```bash
uv run embodied-lab run --environment facility --agent explorer --seed 3
uv run embodied-lab evaluate --environment facility --agent random --agent reactive --agent explorer --episodes 30 --workers 8
```

## The engineering problem

Results from embodied-AI experiments are only meaningful when they can be reproduced and compared.
That requires:

- **Bit-for-bit reproducibility**: the same seed must produce the same map, noise, and trajectory.
- **Correct episode semantics**: *terminated* (reached a terminal state) and *truncated* (hit a time limit) must stay separate, or value estimates are biased.
- **Valid task distributions**: procedurally generated maps must actually be solvable, or "success rate" also measures the generator's bugs.
- **Honest baselines**: a learned agent should be compared against random, naive and optimal reference policies on identical seeds.

## The 3-D robotics lab

**Physics (MuJoCo).** The robot (`models/robots/diffbot.xml`) is a box chassis (configurable
mass, default 4 kg) on two driven wheels and two ball casters. Wheels are driven by velocity-servo
actuators with a 1.5 N·m torque limit, so the robot moves only through wheel–floor friction:
it accelerates more slowly when heavier, stops on friction, is blocked by walls and can push crates.
Gravity, contacts and friction are MuJoCo's; the physics step (default 2 ms) and control rate
(default 20 Hz) are configurable.

**Facility** (`facility`, 20 x 20 m): three rooms joined by two motorised sliding doors (opened by
the facility when the robot approaches, never by agents) and an open doorway; shelving, pillars,
benches; free-body crates, barrels and a ball; five target zones; seeded spawn/goal selection.
`open_arena` is a simpler 20 x 20 m arena.

**Sensing.** 12 rangefinders on a sensor mast (5 m range, seeded Gaussian noise), IMU (gyro,
accelerometer), wheel encoders and velocities, motor torques, contact-based collision events.

**Agents** (`embodied_sim.agents.mobile`) receive a `LabObservation` and return a `WheelCommand`;
each is a perceive → decide → actuate pipeline with no access to the simulator (ADR 0004):

| Agent | Perception / memory | Decision |
|---|---|---|
| `random` | none | random velocity segments |
| `reactive` | current scan only | goal-aligned heading with enough clearance, speed scaled by free space, stuck escape |
| `explorer` | occupancy grid built from its own scans | A* on the inflated map (unknown = free), pure pursuit, reactive safety layer |

Measured by [`benchmarks/b2_lab_navigation.py`](benchmarks/b2_lab_navigation.py) (30 seeds,
120 s limit, default config; Linux x86_64, Python 3.12, MuJoCo 3.17; re-run by CI):

| Environment | Agent | Success | Mean time (successes) | Collisions / episode | Path efficiency |
|---|---|---|---|---|---|
| facility | random | 0% | — | 7.7 | — |
| facility | reactive | 57% | 43.9 s | 1.33 | 0.93 |
| facility | explorer | 100% | 35.0 s | 0.00 | 0.87 |
| open_arena | random | 0% | — | 5.7 | — |
| open_arena | reactive | 100% | 27.3 s | 0.40 | 0.98 |
| open_arena | explorer | 100% | 24.5 s | 0.00 | 0.99 |

The memoryless reactive controller is enough in the open arena but gets trapped by the facility's
walls (concave rooms, doors on the far side). Memory and planning fix that. Path efficiency is the
straight-line distance divided by the distance travelled. Like the GridWorld tables, these numbers
describe this simulator and are not a benchmark claim.

```python
from embodied_sim.agents.mobile import ReactiveNavigationAgent
from embodied_sim.environments.mujoco3d import LabConfig, LabEnvironment
from embodied_sim.evaluation.lab import run_lab_episode

env = LabEnvironment(LabConfig(environment="open_arena"))
obs = env.reset(seed=0)
assert len(obs.scan.ranges) == 12 and obs.drive.wheel_radius == 0.06

result = run_lab_episode(env, ReactiveNavigationAgent(), seed=0)
assert result.success and result.collisions <= 2
assert run_lab_episode(env, ReactiveNavigationAgent(), seed=0) == result  # reproducible
```

**Dashboard** (`web/`, React + TypeScript + Vite + Three.js): interactive 3-D viewport (orbit,
zoom, pan; orbit / follow / top-down cameras) rendering exactly the geoms of the compiled MuJoCo
model (ADR 0003); start / pause / step / reset, seed, speed 0.25–8x, auto-advance; autonomous or
manual (WASD / arrow keys) control; agent and environment selection; robot telemetry, wheel
actuators, IMU; proximity-sensor rays and polar plot; trajectory, planned path and the explorer's
memory map; goal highlight; collision monitor and door states; episode statistics and event log.

**Backend** (`embodied_sim.api`): a `SimulationSession` runs independently of clients, paced to
wall-clock time x speed. `/ws` sends `hello` and `scene` on connect, then `state` frames at 30 Hz
(about 2 kB: body poses, telemetry, sensors, agent and episode state) and `episode_end`,
`settings` and `error` events. Clients send Pydantic-validated commands (`start`, `pause`, `step`,
`reset`, `set_speed`, `set_mode`, `set_agent`, `set_environment`, `set_auto_reset`, `manual`).
REST: `GET /api/health`, `/api/catalog`, `/api/settings`, `/api/episodes`, `POST /api/command`.
Logs are JSON lines.

## Core capabilities (GridWorld)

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
| MuJoCo 3-D lab: robot, facility, sensors, doors, collisions | ✅ Implemented, physics-tested |
| 3-D agents: random, reactive, memory explorer | ✅ Implemented, closed-loop tested |
| 3-D deterministic evaluation (parallel == serial) | ✅ Implemented, tested |
| FastAPI + WebSocket backend | ✅ Implemented, integration-tested |
| React + Three.js dashboard | ✅ Implemented, unit-tested, verified in headless Chrome |
| Parallel multi-seed evaluation (deterministic) | ✅ Implemented, tested (parallel == serial), measured |
| Published benchmarks (B1 GridWorld, B2 3-D navigation, B3 localisation robustness) | ✅ Committed results, re-run in CI with a drift check |
| Release workflow (tag must match pinned versions, wheel attached) | ✅ Implemented (first used for v0.4.1) |
| Learning agents / 3-D Gymnasium adapter | ⏳ Planned |
| SLAM / estimated localisation (pose is ground truth + optional noise) | ⏳ Planned |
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

Python 3.12+ · MuJoCo · NumPy · Pydantic v2 · FastAPI + Uvicorn (WebSockets) · React 19 + TypeScript + Vite + Three.js · Gymnasium (optional `gym` extra) · uv · Ruff · mypy (strict) · pytest · Vitest · GitHub Actions · CodeQL

GridWorld itself remains pure Python; `import embodied_sim` does not import MuJoCo or NumPy.

## Installation

```bash
git clone https://github.com/adiacaguilar/Embodied-AI-Simulation.git
cd Embodied-AI-Simulation
uv sync
```

## Quick start: GridWorld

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
Measured once on an 18-core machine (wall-clock timing, so not re-run in CI; 200 episodes, 24×24
maps, explorer at radius 2): 1 worker 7.7s,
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
uv run pytest --cov            # Python: unit, simulation (MuJoCo), integration, e2e
npm --prefix web test          # web UI unit tests (Vitest)
npm --prefix web run build     # typecheck + production build
uv run python benchmarks/b1_gridworld_baselines.py   # regenerate published results
uv run python benchmarks/b2_lab_navigation.py        # (~7.5 min on 4 cores)
```

3-D lab tests check physical behaviour rather than coordinates: a dropped robot settles on the
floor, equal wheel speeds drive straight at wheel speed, opposite speeds turn in place, friction
stops it, walls block it and register a collision, a heavier chassis accelerates more slowly, it
can push a crate, doors open on approach, and identical seeds reproduce `qpos` bit for bit. The
API tests drive the real simulation over the WebSocket. GridWorld tests cover collision and boundary semantics, terminated vs truncated (including reaching the goal
on the final allowed step), the slip model at p=0 and p=1, map solvability across 200 seeds, BFS
optimality against the planner over 30 maps, reproducibility under noise, and the baseline ordering.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md). CI: format, lint, strict typing, tests (3.12/3.13), wheel
smoke test, benchmark reproduction with drift check, pip-audit, dependency review, CodeQL. Pushing a
`v*` tag runs the release workflow.

## Roadmap

See [ROADMAP.md](ROADMAP.md).

## Known limitations

- 3-D lab: localisation is ground truth plus optional Gaussian noise (no SLAM); sensing is 12
  planar rangefinders (no cameras); one shared simulation session for all browser clients; no
  authentication, so the server binds to `127.0.0.1` by default.
- 3-D lab: MuJoCo is deterministic on a given platform and build; trajectories can differ across
  CPU architectures or MuJoCo versions, so tests assert behaviour, not exact poses.
- 3-D lab: the explorer depends on accurate localisation. It degrades from σ = 0.25 m of position
  error and fails 30% of episodes at σ = 0.5 m (B3). The noise model is white and position-only;
  real, drifting localisation error is likely worse.
- 3-D lab: published results cover 30 seeds per cell (intervals roughly ±15–20 points at
  mid-range success rates) and hand-written baselines only; they describe this simulator, not
  real robots.
- 3-D lab: the reactive agent can be trapped in concave layouts (by design: it is the memoryless
  baseline). The explorer assumes a 24 x 24 m map centred on the origin.
- GridWorld: discrete 4-connected grid.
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
