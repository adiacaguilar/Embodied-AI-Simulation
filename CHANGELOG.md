# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). SemVer; pre-1.0 minor versions may break APIs.

## [0.4.1] - 2026-12-17
### Added
- `benchmarks/`: B1 GridWorld baselines (200 seeds, Wilson intervals, paired McNemar test), B2
  navigation in the MuJoCo lab (30 seeds per cell, trajectory fingerprints, parallel == serial
  check) and B3 robustness to localisation error. Committed results in `benchmarks/results/`.
- CI job `benchmarks-reproduce`: re-runs B1–B3 and fails on drift (`benchmarks/check_drift.py`).
- `release.yml`: on a `v*` tag, checks the tag against every pinned version, tests, builds,
  smoke-tests the wheel and publishes a GitHub release with the wheel and sdist.
- `demo/`: scripted terminal demo (`demo.sh`), asciinema cast and animated SVG for the README.
### Changed
- README: "Measured results" section; the 3-D results table now quotes the CI-reproduced Linux
  x86_64 run (random-agent collisions 7.7 and 5.7 per episode, previously 7.8 and 5.8 on macOS
  arm64); new limitations on localisation sensitivity and sample size.

## [0.4.0] - 2026-11-30
### Added
- MuJoCo 3-D robotics lab: MJCF differential-drive robot (`diffbot`) and environments `facility`
  (20 x 20 m, three rooms, two motorised sliding doors, fixtures, movable objects, target zones) and
  `open_arena`.
- `embodied_sim.physics` (MJCF composition, `PhysicsEngine`), `robots`, `sensors` (rangefinders with
  seeded noise, collision monitor), `environments.mujoco3d` (`LabConfig`, `LabEnvironment`).
- 3-D agents in `embodied_sim.agents.mobile`: `RandomAgent`, `ReactiveNavigationAgent`,
  `MemoryExplorerAgent` (occupancy grid + A* + pure pursuit), structured as perceive → decide → actuate.
- `embodied_sim.evaluation.lab`: seeded rollouts and parallel evaluation identical to serial.
- FastAPI backend with a WebSocket protocol (`/ws`), REST endpoints and JSON-lines logging.
- `embodied-lab` CLI: `serve`, `dev`, `run`, `evaluate`.
- `web/`: React + TypeScript + Vite + Three.js dashboard.
- ADR 0003 (browser renders the compiled model) and ADR 0004 (agent pipeline).
- CI: physics simulation tests, web typecheck/test/build job, `embodied-lab` wheel smoke test.
### Changed
- `embodied_sim/agents.py` moved to `embodied_sim/agents/grid.py`; `embodied_sim.agents` re-exports
  the same names, so imports are unchanged.
- New runtime dependencies: `mujoco`, `numpy`, `fastapi`, `uvicorn`, `websockets`.

## [0.3.0] - 2026-11-30
### Added
- `evaluate(..., workers=N)`: process-pool evaluation, identical to serial and in seed order.
- CLI `evaluate --workers`; `examples/parallel_speedup.py`.

## [0.2.0] - 2026-11-30
### Added
- Key/door mechanics (`K`, `D` layout cells), `has_key` state, `key_reward`, key-aware `shortest_path`.
- Partial observability via `GridWorldConfig.view_radius`; `Observation.visible`.
- `ExplorerAgent` (memory map, optimistic planning, frontier exploration).
- Built-in `LAYOUTS`: `corridor`, `two_rooms`, `maze`.
- Gymnasium adapter `embodied_sim.gym_env.GridWorldGymEnv` (`gym` extra).
- CLI: `--layout`, `--view-radius`; `explorer` agent.
### Changed (breaking)
- `Observation.goal` is now `Position | None` (None only under partial observability); use `require_goal()`.
- `shortest_path` world arguments after `width` are keyword-only.
- Test runs treat warnings as errors.

## [0.1.0] - 2026-11-30
### Added
- GridWorld with slip noise and time limits, solvable procedural maps, baseline agents, rollouts, CLI.
