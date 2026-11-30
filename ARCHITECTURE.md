# Architecture — Embodied AI Simulation

> Describes the implementation at **v0.4.0**. Sections marked *Planned* are not implemented.

## 1. Purpose and scope

A small simulation kernel for agent experiments in which **reproducibility and correct episode
semantics come first**. v0.1 provides one environment (GridWorld) and the harness to evaluate
agents on it; the `Environment` contract is designed so richer simulators can be added behind it.

## 2. Components

| Module | Responsibility |
|---|---|
| `core.py` | `Action`, `Position`, `Observation`, `StepResult`, `Environment` protocol |
| `gridworld.py` | `GridWorldConfig`, `GridWorld` dynamics, procedural generation, ASCII layout parsing, `shortest_path` (BFS) |
| `agents/grid.py` (re-exported by `agents`) | `Agent` protocol, `RandomAgent`, `GreedyAgent`, `PlannerAgent`, `ExplorerAgent` |
| `gym_env.py` | `GridWorldGymEnv` (optional `gym` extra), fixed-shape NumPy observation encoding |
| `rollout.py` | `run_episode`, `evaluate`, `EpisodeResult`, `EvaluationSummary` |
| `cli.py` | `embodied-sim evaluate | render` |

Dependency direction: `cli → rollout → {agents → gridworld} → core`; `errors` is a leaf.

The 3-D lab (v0.4.0) adds the modules in section 9. `import embodied_sim` does not import
MuJoCo, NumPy or FastAPI.

## 3. Step semantics

```mermaid
flowchart TD
    A[step action] --> B{episode active?}
    B -->|no| X[EpisodeOverError]
    B -->|yes| C{rng < slip_probability?}
    C -->|yes| D[executed = random other action]
    C -->|no| E[executed = action]
    D --> F[target = position + delta]
    E --> F
    F --> G{wall or out of bounds?}
    G -->|yes| H[stay; reward += collision_reward]
    G -->|no| I[move]
    H --> J[reward += step_reward]
    I --> J
    J --> K{at goal?}
    K -->|yes| L[reward += goal_reward; terminated]
    K -->|no| M{step ≥ max_steps?}
    M -->|yes| N[truncated]
    M -->|no| O[continue]
```

Reaching the goal on the last allowed step is **terminated**, not truncated (tested).

## 4. Determinism model

```mermaid
sequenceDiagram
    participant R as run_episode(seed)
    participant E as GridWorld
    participant A as Agent
    R->>E: reset(seed) → new Random(seed): map generation, then slip draws
    R->>A: reset(seed) → agent's own Random(seed)
    loop until done
        R->>A: act(obs)
        R->>E: step(action)
    end
```

The environment and the agent each own a `random.Random` instance, re-created from the seed on every
reset. There is no global RNG state, so episodes are independent of execution order. This is why
`evaluate` can share one agent instance across seeds and still reproduce every episode exactly.

## 4b. Keys, doors and partial observability (v0.2.0)

- State gains `has_key`. A door cell is passable only while `has_key`; stepping on a key sets it.
  `shortest_path` searches the product space (position × has_key), so solvability checks and the
  planner are exact for key/door tasks (BFS stays optimal over the expanded graph).
- With `view_radius = r`, the observation includes only walls, doors, keys and the goal within
  Chebyshev distance `r`; `goal` is `None` until seen; `visible` lists the in-view cells.
  Full-information agents (`GreedyAgent`, `PlannerAgent`) refuse partial observations rather than
  silently misbehaving.

```mermaid
flowchart TD
    O[observation] --> M[update memory: seen cells, walls, doors, keys, goal]
    M --> K{goal known and reachable<br/>on remembered map?}
    K -->|yes| P[key-aware BFS to goal<br/>unseen cells assumed free]
    K -->|no| F[BFS to nearest unseen cell<br/>frontier exploration]
    P --> A[first action]
    F --> A
```

The explorer is complete on finite solvable maps. Each step either follows a path that is
optimal under current knowledge or reveals new cells. Wrong optimistic assumptions are corrected
when cells come into view, and the reachable unseen set only shrinks.

## 4c. Parallel evaluation (v0.3.0)

`evaluate(env_factory, agent_factory, seeds, workers=N)` splits seeds into contiguous chunks of
size ⌈n / 4N⌉ and runs them in a `ProcessPoolExecutor`. Each worker builds its own agent and
environments from the factories, which must be picklable (classes or `functools.partial`). Results
are reassembled in chunk order, so the output is in seed order and identical to a serial run. That
equality follows from per-instance seeding (ADR 0001) and is pinned by a test. Small chunks
(about 4 per worker) balance load when episode lengths vary.

## 5. Procedural generation

Sample start and goal, sample `⌊density × cells⌋` walls from the remaining cells, then accept only if
BFS finds a path. If no solvable map is found within 1 000 attempts, `GenerationError` is raised:
an explicit failure, rather than silently returning an unsolvable map.

## 6. Interfaces

```python
class Environment(Protocol):
    def reset(self, seed: int | None = None) -> Observation: ...
    def step(self, action: Action) -> StepResult: ...


class Agent(Protocol):
    name: str

    def reset(self, seed: int | None = None) -> None: ...
    def act(self, observation: Observation) -> Action: ...
```

## 7. Security boundaries

The package performs no I/O beyond the CLI's stdout. Inputs that cross a boundary:

| Input | Control |
|---|---|
| CLI flags / `GridWorldConfig` | Pydantic bounds (grid ≤ 256×256, density ≤ 0.6, max_steps ≤ 10⁶) cap CPU and memory use |
| ASCII layouts | Character whitelist, rectangular check, exactly one start and one goal, reachability check |

## 8. Operational considerations

- Complexity: `step` is O(1); `PlannerAgent.act` is O(cells) per step (BFS replan); generation is O(attempts × cells).
- No logging in the hot path.

## 9. MuJoCo 3-D robotics lab (v0.4.0)

### 9.1 Modules

| Module | Responsibility |
|---|---|
| `models/robots/diffbot.xml` | MJCF differential-drive robot: chassis, 2 driven wheels (velocity servos, torque-limited), 2 ball casters, 12 rangefinders, IMU, encoders |
| `models/environments/*.xml` | `facility` (20 x 20 m, 3 rooms, 2 motorised doors) and `open_arena`. Naming conventions: `target_*`, `spawn_*`, `door_*`, `movable_*` |
| `physics/mjcf.py` | Merge robot fragment into an environment; patch chassis mass and timestep |
| `physics/engine.py` | `PhysicsEngine`: owns `MjModel`/`MjData`, name lookups, stepping |
| `robots/interfaces.py`, `robots/kinematics.py` | Pure-Python types (`LabObservation`, `WheelCommand`, `Pose2D`, ...) and differential-drive kinematics |
| `robots/diffdrive.py` | `DifferentialDriveRobot`: applies wheel commands to actuators, reads proprioception; drive geometry read from the compiled model |
| `sensors/range.py`, `sensors/collision.py` | Rangefinders with max range + seeded noise; contact-based collision events |
| `environments/mujoco3d/` | `LabConfig` (Pydantic), `DoorController`, `LabEnvironment` (reset/step, terminated vs truncated, rewards, episode stats) |
| `agents/mobile.py`, `agents/mapping.py` | `RandomAgent`, `ReactiveNavigationAgent`, `MemoryExplorerAgent`; occupancy grid, dilation, A* |
| `evaluation/lab.py` | `run_lab_episode`, `evaluate_lab` (parallel == serial) |
| `visualization/scene.py` | Scene description from the compiled model (ADR 0003) |
| `api/` | `SimulationSession` (lifecycle, pacing, streaming), FastAPI app, WebSocket schema, JSON logging |
| `lab_cli.py` | `embodied-lab serve | dev | run | evaluate` |
| `web/` | React + TypeScript + Vite + Three.js dashboard |

Dependency direction: `api → {evaluation, visualization} → environments.mujoco3d → {robots,
sensors, physics}`; `agents.mobile → robots.interfaces` only (agents never import the physics).

### 9.2 Data flow

```mermaid
flowchart LR
    subgraph Backend [Python backend]
        AG[Agent<br/>perceive → decide → actuate] -->|WheelCommand| ENV[LabEnvironment]
        ENV -->|ctrl| MJ[MuJoCo<br/>mj_step x substeps]
        MJ --> SEN[rangefinders, IMU,<br/>encoders, contacts]
        SEN -->|LabObservation| AG
        DOOR[DoorController] -->|door ctrl| MJ
        ENV --> SES[SimulationSession<br/>pacing + snapshots]
    end
    SES -->|scene once, state @30 Hz| WS((WebSocket /ws))
    WS -->|commands| SES
    WS --> UI[React dashboard<br/>Three.js viewport]
```

### 9.3 Step semantics and timing

One `step(command)` is one control period: the command sets the wheel servo targets, doors are
updated, and physics advances `substeps = round(1 / (control_hz * timestep))` steps (defaults:
2 ms physics, 20 Hz control, 25 substeps). `terminated` when the robot centre is inside the goal
zone; `truncated` at `max_episode_time`. Reward: progress towards the goal minus a time penalty,
minus a penalty per new collision event, plus a goal bonus.

`reset(seed)` derives spawn, goal, object jitter and sensor/pose noise from `seed` with
instance-owned NumPy generators (same model as ADR 0001), settles contacts for 0.2 s, then sets
time to 0. Same seed + same commands reproduce `qpos` bit for bit on the same platform/build.

### 9.4 Runtime (backend)

```mermaid
sequenceDiagram
    participant B as Browser
    participant WS as /ws handler
    participant S as SimulationSession
    participant T as worker thread
    B->>WS: connect
    WS->>B: hello (catalogue, settings), scene
    loop every 1/120 s (run task)
        S->>T: advance(n) where n = wall dt * speed / control_dt
    end
    loop every 1/stream_hz (stream task)
        S->>S: snapshot under lock
        S-->>B: state frame (dropped if client is slow)
    end
    B->>WS: {"type": "set_agent", "agent": "reactive"}
    WS->>S: handle (Pydantic-validated)
    S-->>B: settings event
```

`MAX_CATCH_UP` bounds the work per pacing tick, so a stalled event loop slows the simulation
instead of making it jump. Manual tele-operation has a 0.5 s dead-man timeout.

### 9.5 Security boundaries (lab server)

| Input | Control |
|---|---|
| WebSocket / REST commands | Discriminated Pydantic union, `extra="forbid"`, numeric bounds (speed 0.1–20, seed < 2^31) |
| `LabConfig` / `SessionConfig` | Bounds on timestep, control rate, mass, episode length cap CPU use |
| Network exposure | Binds to `127.0.0.1` by default; there is no authentication, so do not expose it publicly |
| MJCF files | Only package-bundled models are loaded; no user-supplied XML reaches the parser |

## 10. Planned architecture

```mermaid
flowchart LR
    ENV[Environment protocol] --> GW[GridWorld]
    ENV --> PH[MuJoCo 3-D lab<br/>implemented v0.4.0]
    ENV --> MP[Manipulators, cameras<br/><i>planned</i>]
    AG[Agent protocol] --> LLM[LLM agent via Autonomous-Agent-Runtime<br/><i>planned</i>]
```

Decisions: [`docs/design-decisions/`](docs/design-decisions/).
