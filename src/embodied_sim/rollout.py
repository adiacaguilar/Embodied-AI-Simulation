"""Episode rollouts and multi-seed evaluation."""

from __future__ import annotations

import os
import statistics
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from embodied_sim.agents import Agent
from embodied_sim.core import Action, Environment, Position


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    seed: int
    total_reward: float
    steps: int
    success: bool
    truncated: bool
    trajectory: tuple[Position, ...]
    actions: tuple[Action, ...]


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    agent: str
    episodes: int
    success_rate: float
    mean_reward: float
    mean_steps: float
    mean_steps_on_success: float | None


def run_episode(env: Environment, agent: Agent, seed: int) -> EpisodeResult:
    """Run one episode. Environment and agent are both seeded, so results are reproducible."""
    obs = env.reset(seed=seed)
    agent.reset(seed=seed)
    trajectory = [obs.agent]
    actions: list[Action] = []
    total = 0.0
    while True:
        action = agent.act(obs)
        result = env.step(action)
        obs = result.observation
        actions.append(action)
        trajectory.append(obs.agent)
        total += result.reward
        if result.done:
            return EpisodeResult(
                seed=seed,
                total_reward=total,
                steps=obs.step,
                success=result.terminated,
                truncated=result.truncated,
                trajectory=tuple(trajectory),
                actions=tuple(actions),
            )


def _run_chunk(
    env_factory: Callable[[], Environment],
    agent_factory: Callable[[], Agent],
    seeds: Sequence[int],
) -> list[EpisodeResult]:
    agent = agent_factory()
    return [run_episode(env_factory(), agent, s) for s in seeds]


def evaluate(
    env_factory: Callable[[], Environment],
    agent_factory: Callable[[], Agent],
    seeds: Sequence[int],
    *,
    workers: int = 1,
) -> tuple[EvaluationSummary, list[EpisodeResult]]:
    """Evaluate an agent over ``seeds``.

    With ``workers > 1`` seeds are split into small contiguous chunks run in a process pool.
    Because every episode re-seeds both environment and agent (ADR 0001), results are
    identical to a serial run and are returned in seed order. Factories must be picklable
    (classes, ``functools.partial``), not lambdas.
    """
    if not seeds:
        raise ValueError("at least one seed is required")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    agent_name = agent_factory().name
    workers = min(workers, len(seeds), os.cpu_count() or 1)
    if workers == 1:
        episodes = _run_chunk(env_factory, agent_factory, seeds)
    else:
        # ~4 chunks per worker: episode lengths vary widely, so finer chunks balance load.
        size = max(1, -(-len(seeds) // (workers * 4)))
        chunks = [list(seeds[i : i + size]) for i in range(0, len(seeds), size)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_chunk, env_factory, agent_factory, c) for c in chunks]
            episodes = [e for f in futures for e in f.result()]
    successes = [e for e in episodes if e.success]
    return (
        EvaluationSummary(
            agent=agent_name,
            episodes=len(episodes),
            success_rate=len(successes) / len(episodes),
            mean_reward=statistics.fmean(e.total_reward for e in episodes),
            mean_steps=statistics.fmean(e.steps for e in episodes),
            mean_steps_on_success=(
                statistics.fmean(e.steps for e in successes) if successes else None
            ),
        ),
        episodes,
    )
