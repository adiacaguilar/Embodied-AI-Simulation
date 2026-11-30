# Roadmap

Items move to ✅ only when implemented and tested.

## Phase 1 — Engineering foundation ✅
- ✅ Environment contract, GridWorld with slip and time limits, solvable procedural maps
- ✅ Baseline agents, rollout and evaluation harness, CLI
- ✅ CI (lint, strict types, tests on 3.12/3.13, build smoke, pip-audit, dependency review, CodeQL)

## Phase 2 — Richer tasks 🔜
- Partial observability (egocentric field of view)
- Multi-goal and key/door tasks requiring memory
- Gymnasium adapter for use with standard RL libraries

## Phase 3 — Embodiment and agents ⏳
- Continuous 2-D physics environment
- LLM-driven agents through Autonomous-Agent-Runtime, scored with AI-Safety-Reliability-Framework
- Vectorised / parallel rollouts
