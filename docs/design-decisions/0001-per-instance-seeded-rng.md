# ADR 0001 — Per-instance seeded RNGs; no global randomness

- Status: Accepted
- Date: 2026-11-30

## Context
Experiments must be exactly reproducible, including under stochastic dynamics, and independent of
the order in which episodes run (for future parallel evaluation).

## Decision
Each environment and agent owns a `random.Random` created from the seed on every `reset`. Nothing
touches the module-level `random` state. Config is immutable (`frozen` Pydantic model).

## Consequences
- Same seed gives an identical map, noise sequence and trajectory; tests assert equality of whole `EpisodeResult`s.
- Episodes can be parallelised later without changing results.
- Results are reproducible per Python version. CPython does not guarantee identical streams for `choice`/`sample` across versions, so tests assert behavioural properties, not exact numbers.
