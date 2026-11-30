import functools

import pytest

from embodied_sim import ExplorerAgent, GridWorld, GridWorldConfig, RandomAgent, evaluate

CFG = GridWorldConfig(
    height=10, width=10, obstacle_density=0.25, slip_probability=0.2, view_radius=2, max_steps=300
)


@pytest.mark.parametrize("agent", [RandomAgent, ExplorerAgent])
def test_parallel_results_are_identical_to_serial(agent: type[RandomAgent | ExplorerAgent]) -> None:
    factory = functools.partial(GridWorld, CFG)
    seeds = list(range(23))  # not divisible by the worker count
    serial = evaluate(factory, agent, seeds)
    parallel = evaluate(factory, agent, seeds, workers=4)
    assert parallel == serial
    assert [e.seed for e in parallel[1]] == seeds


def test_worker_validation() -> None:
    with pytest.raises(ValueError, match="workers"):
        evaluate(GridWorld, RandomAgent, [0], workers=0)
