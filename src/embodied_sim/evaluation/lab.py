"""Seeded rollouts and multi-seed evaluation for the MuJoCo 3-D lab.

Same determinism model as :func:`embodied_sim.rollout.evaluate` (ADR 0001): every episode
reseeds its environment and agent, so a parallel run returns exactly the serial results.
"""

from __future__ import annotations

import os
import statistics
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from embodied_sim.agents.mobile import MobileAgent
from embodied_sim.environments.mujoco3d.env import LabEnvironment


@dataclass(frozen=True, slots=True)
class LabEpisodeResult:
    seed: int
    success: bool
    truncated: bool
    steps: int
    sim_time: float
    total_reward: float
    distance_travelled: float
    collisions: int
    initial_goal_distance: float
    final_goal_distance: float
    trajectory: tuple[tuple[float, float], ...]


@dataclass(frozen=True, slots=True)
class LabEvaluationSummary:
    agent: str
    environment: str
    episodes: int
    success_rate: float
    mean_time_on_success: float | None
    mean_collisions: float
    mean_reward: float
    mean_path_efficiency: float | None  # straight-line distance / distance travelled, successes


def run_lab_episode(env: LabEnvironment, agent: MobileAgent, seed: int) -> LabEpisodeResult:
    obs = env.reset(seed=seed)
    agent.reset(seed=seed)
    trajectory = [(obs.pose.x, obs.pose.y)]
    while True:
        result = env.step(agent.act(obs))
        obs = result.observation
        pose = env.robot.pose()
        trajectory.append((round(pose.x, 4), round(pose.y, 4)))
        if result.done:
            s = env.stats
            return LabEpisodeResult(
                seed=seed,
                success=result.terminated,
                truncated=result.truncated,
                steps=s.steps,
                sim_time=s.sim_time,
                total_reward=s.total_reward,
                distance_travelled=s.distance_travelled,
                collisions=s.collisions,
                initial_goal_distance=s.initial_goal_distance,
                final_goal_distance=s.goal_distance,
                trajectory=tuple(trajectory),
            )


def _run_chunk(
    env_factory: Callable[[], LabEnvironment],
    agent_factory: Callable[[], MobileAgent],
    seeds: Sequence[int],
) -> list[LabEpisodeResult]:
    env, agent = env_factory(), agent_factory()
    return [run_lab_episode(env, agent, s) for s in seeds]


def summarize(
    agent: str, environment: str, episodes: Sequence[LabEpisodeResult]
) -> LabEvaluationSummary:
    wins = [e for e in episodes if e.success]
    return LabEvaluationSummary(
        agent=agent,
        environment=environment,
        episodes=len(episodes),
        success_rate=len(wins) / len(episodes),
        mean_time_on_success=statistics.fmean(e.sim_time for e in wins) if wins else None,
        mean_collisions=statistics.fmean(e.collisions for e in episodes),
        mean_reward=statistics.fmean(e.total_reward for e in episodes),
        mean_path_efficiency=(
            statistics.fmean(
                min(1.0, e.initial_goal_distance / max(e.distance_travelled, 1e-9)) for e in wins
            )
            if wins
            else None
        ),
    )


def evaluate_lab(
    env_factory: Callable[[], LabEnvironment],
    agent_factory: Callable[[], MobileAgent],
    seeds: Sequence[int],
    *,
    workers: int = 1,
) -> tuple[LabEvaluationSummary, list[LabEpisodeResult]]:
    """Evaluate an agent over ``seeds``; factories must be picklable when ``workers > 1``."""
    if not seeds:
        raise ValueError("at least one seed is required")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    workers = min(workers, len(seeds), os.cpu_count() or 1)
    if workers == 1:
        episodes = _run_chunk(env_factory, agent_factory, seeds)
    else:
        size = max(1, -(-len(seeds) // (workers * 2)))
        chunks = [list(seeds[i : i + size]) for i in range(0, len(seeds), size)]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_chunk, env_factory, agent_factory, c) for c in chunks]
            episodes = [e for f in futures for e in f.result()]
    environment = env_factory().config.environment
    return summarize(agent_factory().name, environment, episodes), episodes
