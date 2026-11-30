from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from embodied_sim import __version__
from embodied_sim.lab_cli import main


def test_run_prints_episode_json(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["run", "--environment", "open_arena", "--agent", "reactive", "--max-time", "5"])
    assert code == 0
    data = json.loads(capsys.readouterr().out)
    assert data["seed"] == 0
    assert "trajectory" not in data
    assert data["sim_time"] <= 5.0 + 1e-6


def test_run_with_trajectory(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--max-time", "1", "--trajectory", "--agent", "random"]) == 0
    assert len(json.loads(capsys.readouterr().out)["trajectory"]) == 21


def test_evaluate_two_agents(capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "evaluate",
            "--agent",
            "random",
            "--agent",
            "reactive",
            "--episodes",
            "2",
            "--environment",
            "open_arena",
            "--max-time",
            "3",
        ]
    )
    assert code == 0
    results = json.loads(capsys.readouterr().out)["results"]
    assert [r["agent"] for r in results] == ["random", "reactive"]
    assert all(r["episodes"] == 2 for r in results)


def test_invalid_parameters_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--robot-mass", "-1"]) == 2
    assert "error" in capsys.readouterr().err


def test_serve_without_built_ui_explains_how_to_build(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["serve", "--static-dir", str(tmp_path)]) == 2
    assert "npm --prefix web" in capsys.readouterr().err


def test_entry_point_version() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "embodied_sim.lab_cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert __version__ in out.stdout
