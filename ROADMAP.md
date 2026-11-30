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

## Future (unscheduled)
- LLM-driven agents through Autonomous-Agent-Runtime, scored with AI-Safety-Reliability-Framework
- Continuous 2-D physics environment
- Occlusion-aware partial observability
