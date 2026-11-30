import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from embodied_sim import LAYOUTS, GridWorld, GridWorldConfig, PlannerAgent
from embodied_sim.gym_env import DOOR, GOAL, KEY, WALL, GridWorldGymEnv


def make(radius: int | None = None, layout: str = "two_rooms") -> GridWorldGymEnv:
    cfg = GridWorldConfig(view_radius=radius)
    return GridWorldGymEnv(GridWorld(cfg, layout=LAYOUTS[layout]), render_mode="ansi")


@pytest.mark.parametrize("radius", [None, 2])
def test_passes_gymnasium_env_checker(radius: int | None) -> None:
    check_env(make(radius), skip_render_check=True)


def test_observation_encoding() -> None:
    obs, info = make().reset(seed=0)
    assert info == {}
    assert obs["agent"].tolist() == [1, 1]
    assert obs["goal"].tolist() == [3, 7]
    assert int(obs["has_key"]) == 0
    grid = obs["grid"]
    assert (grid[0, 0], grid[3, 4], grid[3, 2], grid[3, 7]) == (WALL, DOOR, KEY, GOAL)
    hidden, _ = make(radius=1).reset(seed=0)
    assert hidden["goal"].tolist() == [-1, -1]
    assert not (hidden["grid"] == GOAL).any()


def test_episode_through_gym_api_matches_native_rollout() -> None:
    native_env = GridWorld(layout=LAYOUTS["maze"])
    agent = PlannerAgent()
    o = native_env.reset(seed=0)
    env = make(layout="maze")
    obs, _ = env.reset(seed=0)
    total, steps, terminated, truncated = 0.0, 0, False, False
    while not (terminated or truncated):
        action = agent.act(o)
        o = native_env.step(action).observation
        obs, reward, terminated, truncated, info = env.step(np.int64(action))
        total += float(reward)
        steps += 1
        assert isinstance(info["executed_action"], int)
    assert terminated
    assert obs["agent"].tolist() == [o.agent.row, o.agent.col]
    assert "A" in (env.render() or "")


def test_reset_without_seed_and_invalid_render_mode() -> None:
    env = make()
    env.reset()
    with pytest.raises(ValueError, match="render_mode"):
        GridWorldGymEnv(GridWorld(), render_mode="human")
    assert GridWorldGymEnv(GridWorld()).render() is None
