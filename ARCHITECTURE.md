# Architecture — Embodied AI Simulation

> Describes the implementation at **v0.1.0**. Sections marked *Planned* are not implemented.

## 1. Purpose and scope

A small simulation kernel for agent experiments in which **reproducibility and correct episode
semantics come first**. v0.1 provides one environment (GridWorld) and the harness to evaluate
agents on it; the `Environment` contract is designed so richer simulators can be added behind it.

## 2. Components

| Module | Responsibility |
|---|---|
| `core.py` | `Action`, `Position`, `Observation`, `StepResult`, `Environment` protocol |
| `gridworld.py` | `GridWorldConfig`, `GridWorld` dynamics, procedural generation, ASCII layout parsing, `shortest_path` (BFS) |
| `agents.py` | `Agent` protocol, `RandomAgent`, `GreedyAgent`, `PlannerAgent` |
| `rollout.py` | `run_episode`, `evaluate`, `EpisodeResult`, `EvaluationSummary` |
| `cli.py` | `embodied-sim evaluate | render` |

Dependency direction: `cli → rollout → {agents → gridworld} → core`; `errors` is a leaf.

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

## 9. Planned architecture

```mermaid
flowchart LR
    ENV[Environment protocol] --> GW[GridWorld]
    ENV --> PO[Partially observable GridWorld<br/><i>planned</i>]
    ENV --> PH[Continuous 2-D physics<br/><i>planned</i>]
    ENV --> GYM[Gymnasium adapter<br/><i>planned</i>]
    AG[Agent protocol] --> LLM[LLM agent via Autonomous-Agent-Runtime<br/><i>planned</i>]
```

Decisions: [`docs/design-decisions/`](docs/design-decisions/).
