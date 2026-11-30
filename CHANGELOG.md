# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). SemVer; pre-1.0 minor versions may break APIs.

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
