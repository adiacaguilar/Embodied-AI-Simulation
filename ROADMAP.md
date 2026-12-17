# Roadmap

Items move to ✅ only when implemented and tested.

## Phase 1 — Engineering foundation ✅
- ✅ Environment contract, GridWorld with slip and time limits, solvable procedural maps
- ✅ Baseline agents, rollout and evaluation harness, CLI
- ✅ CI (lint, strict types, tests on 3.12/3.13, build smoke, pip-audit, dependency review, CodeQL)

## Phase 2 — Richer tasks ✅ (v0.2.0)
- ✅ Partial observability (view radius) and a memory-based explorer
- ✅ Key/door tasks with key-aware solvability and planning
- ✅ Gymnasium adapter (passes `check_env`)

## Phase 3 — Scale ✅ (v0.3.0)
- ✅ Parallel, deterministic multi-seed evaluation (identical to serial; 5.2× at 8 workers, measured)

## Phase 4 — MuJoCo 3-D robotics lab ✅ (v0.4.0)
- ✅ MJCF differential-drive robot (wheel actuators, casters, 12 rangefinders, IMU, encoders)
- ✅ 20 x 20 m indoor facility with motorised doors, fixtures, movable objects, target zones; open arena
- ✅ `LabEnvironment` with seeded resets, terminated/truncated semantics, collision monitoring
- ✅ Random, reactive and memory-explorer (occupancy grid + A*) agents; deterministic parallel evaluation
- ✅ FastAPI + WebSocket backend with an independent simulation lifecycle
- ✅ React + Three.js dashboard: 3-D viewport, controls, tele-operation, telemetry, sensors, statistics

## Phase 4.1 — Measured results ✅ (v0.4.1)
- ✅ Published, seeded benchmarks (GridWorld baselines, 3-D navigation, localisation robustness)
- ✅ CI re-runs them and fails on drift; release workflow tied to pinned versions

## Phase 5 — Next milestone (proposed)
- Gymnasium adapter for the 3-D lab (continuous action space) and a learned-policy baseline (PPO)
- Simulated SLAM: localisation from odometry + scans instead of the ground-truth pose
- Camera sensor (MuJoCo offscreen rendering) and a depth-image observation mode
- Scenario files: user-defined layouts validated against the MJCF naming conventions

## Future (unscheduled)
- LLM-driven agents through Autonomous-Agent-Runtime, scored with AI-Safety-Reliability-Framework
- Occlusion-aware partial observability in GridWorld
- Multi-robot scenes; per-client simulation sessions
