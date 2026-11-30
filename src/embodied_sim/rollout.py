"""Episode rollouts and multi-seed evaluation."""

from __future__ import annotations

import statistics
from collections.abc import Callable, Sequence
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


def evaluate(
    env_factory: Callable[[], Environment],
    agent_factory: Callable[[], Agent],
    seeds: Sequence[int],
) -> tuple[EvaluationSummary, list[EpisodeResult]]:
    if not seeds:
        raise ValueError("at least one seed is required")
    agent = agent_factory()
    episodes = [run_episode(env_factory(), agent, s) for s in seeds]
    successes = [e for e in episodes if e.success]
    return (
        EvaluationSummary(
            agent=agent.name,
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
