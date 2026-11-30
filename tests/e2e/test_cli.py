import json
import os
import subprocess
import sys

from embodied_sim import __version__


def run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "embodied_sim", *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
        env=dict(os.environ),
    )


def test_version() -> None:
    assert run("--version").stdout.strip() == f"embodied-sim {__version__}"


def test_evaluate_compares_agents() -> None:
    proc = run("evaluate", "--agent", "planner", "--agent", "random", "--episodes", "10")
    assert proc.returncode == 0, proc.stderr
    results = {r["agent"]: r for r in json.loads(proc.stdout)["results"]}
    assert results["planner"]["success_rate"] == 1.0
    assert results["random"]["episodes"] == 10


def test_render_is_deterministic() -> None:
    a, b = run("render", "--seed", "3", "--size", "6"), run("render", "--seed", "3", "--size", "6")
    assert a.stdout == b.stdout
    lines = a.stdout.strip().splitlines()
    assert len(lines) == 6
    assert "".join(lines).count("A") == 1


def test_invalid_config_exits_2() -> None:
    proc = run("render", "--slip", "2.0")
    assert proc.returncode == 2
    assert "slip_probability" in proc.stderr


def test_layout_and_view_radius_options() -> None:
    proc = run(
        "evaluate",
        "--agent",
        "explorer",
        "--layout",
        "two_rooms",
        "--view-radius",
        "1",
        "--episodes",
        "3",
        "--max-steps",
        "400",
    )
    assert proc.returncode == 0, proc.stderr
    result = json.loads(proc.stdout)["results"][0]
    assert (result["agent"], result["success_rate"]) == ("explorer", 1.0)
    render = run("render", "--layout", "two_rooms")
    assert "K" in render.stdout
    assert "D" in render.stdout
