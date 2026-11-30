# ADR 0002 — Partial observability via an optional goal, not a second observation type

- Status: Accepted
- Date: 2026-11-30

## Context
Partial observability needs observations that may lack the goal and contain only nearby objects.
Options were a separate `LocalObservation` type with generic environment/agent protocols, or
extending the existing `Observation`.

## Decision
Extend `Observation`: `goal` becomes `Position | None`, plus `visible`, `doors`, `keys`, `has_key`.
Agents that need full information call `observation.require_goal()`, which raises a clear error
under partial observability.

## Alternatives considered
- **Generic `Environment[ObsT]` / `Agent[ObsT]` with two observation types**: more type-precise, but
  it doubles the surface area of rollout, evaluation and the Gymnasium adapter for little gain at this size.

## Consequences
- One rollout/evaluation path for both modes.
- `goal` being optional is a breaking change for third-party agents (acceptable in 0.x; noted in CHANGELOG).
