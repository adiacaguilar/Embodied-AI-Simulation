"""Command-line entry point for the 3-D lab: ``embodied-lab``.

* ``serve``    — backend + built web UI on one port (default http://localhost:3000).
* ``dev``      — backend on :8765 plus the Vite dev server on :3000 (hot reload).
* ``run``      — one headless episode, printed as JSON.
* ``evaluate`` — multi-seed evaluation of 3-D agents (deterministic, optionally parallel).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from pydantic import ValidationError

from embodied_sim import __version__
from embodied_sim.agents.mobile import MOBILE_AGENTS
from embodied_sim.environments.mujoco3d.config import ENVIRONMENTS, LabConfig
from embodied_sim.errors import SimulationError

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_DIR = Path(os.environ.get("EMBODIED_LAB_WEB_DIR", REPO_ROOT / "web"))


def _lab_config(args: argparse.Namespace) -> LabConfig:
    return LabConfig(
        environment=args.environment,
        timestep=args.timestep,
        control_hz=args.control_hz,
        robot_mass=args.robot_mass,
        max_episode_time=args.max_time,
    )


def _session_config(args: argparse.Namespace) -> object:
    from embodied_sim.api.session import SessionConfig  # noqa: PLC0415 - heavy, optional path

    return SessionConfig(
        environment=args.environment,
        agent=args.agent,
        seed=args.seed,
        speed=args.speed,
        stream_hz=args.stream_hz,
        timestep=args.timestep,
        control_hz=args.control_hz,
        robot_mass=args.robot_mass,
        max_episode_time=args.max_time,
        autostart=not args.paused,
    )


def _serve_app(args: argparse.Namespace, static_dir: Path | None, port: int) -> int:
    import uvicorn  # noqa: PLC0415

    from embodied_sim.api.app import create_app  # noqa: PLC0415
    from embodied_sim.api.logging_setup import configure_logging  # noqa: PLC0415
    from embodied_sim.api.session import SessionConfig  # noqa: PLC0415

    configure_logging(args.log_level)
    config = _session_config(args)
    assert isinstance(config, SessionConfig)  # noqa: S101 - narrowing for mypy
    app = create_app(config, static_dir=static_dir)
    uvicorn.run(app, host=args.host, port=port, log_config=None, access_log=False)
    return 0


def _serve(args: argparse.Namespace) -> int:
    static = Path(args.static_dir) if args.static_dir else WEB_DIR / "dist"
    if not (static / "index.html").is_file():
        print(
            f"error: web UI not built ({static / 'index.html'} missing).\n"
            "  build it:   npm --prefix web install && npm --prefix web run build\n"
            "  or develop: uv run embodied-lab dev",
            file=sys.stderr,
        )
        return 2
    print(f"Embodied AI lab: http://{args.host}:{args.port}", file=sys.stderr)
    return _serve_app(args, static, args.port)


def _dev(args: argparse.Namespace) -> int:  # pragma: no cover - interactive process management
    npm = shutil.which("npm")
    if npm is None:
        print("error: npm not found; install Node.js 20+ to run the web UI", file=sys.stderr)
        return 2
    if not (WEB_DIR / "node_modules").is_dir():
        print("installing web dependencies (first run) ...", file=sys.stderr)
        subprocess.run([npm, "install"], cwd=WEB_DIR, check=True)  # noqa: S603
    env = {**os.environ, "LAB_API_PORT": str(args.api_port)}
    # npm starts Vite as a grandchild; give it its own process group so stopping the lab stops
    # the whole tree instead of leaving an orphaned dev server holding the port.
    posix = os.name == "posix"
    vite = subprocess.Popen(  # noqa: S603
        [npm, "run", "dev", "--", "--port", str(args.port), "--strictPort"],
        cwd=WEB_DIR,
        env=env,
        start_new_session=posix,
    )
    print(f"Embodied AI lab (dev): http://localhost:{args.port}", file=sys.stderr)

    def _exit(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    # Uvicorn re-raises SIGTERM after its own shutdown; turn it into SystemExit so the cleanup
    # below runs instead of the process dying with Vite still alive.
    signal.signal(signal.SIGTERM, _exit)
    try:
        return _serve_app(args, None, args.api_port)
    finally:
        if posix:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(vite.pid, signal.SIGTERM)
        else:
            vite.terminate()
        try:
            vite.wait(timeout=10)
        except subprocess.TimeoutExpired:
            vite.kill()


def _run(args: argparse.Namespace) -> int:
    from embodied_sim.environments.mujoco3d.env import LabEnvironment  # noqa: PLC0415
    from embodied_sim.evaluation.lab import run_lab_episode  # noqa: PLC0415

    result = run_lab_episode(
        LabEnvironment(_lab_config(args)), MOBILE_AGENTS[args.agent](), args.seed
    )
    data = asdict(result)
    if not args.trajectory:
        data.pop("trajectory")
    print(json.dumps(data, indent=2))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from embodied_sim.environments.mujoco3d.env import LabEnvironment  # noqa: PLC0415
    from embodied_sim.evaluation.lab import evaluate_lab  # noqa: PLC0415

    cfg = _lab_config(args)
    seeds = list(range(args.seed, args.seed + args.episodes))
    rows = []
    for name in args.agents:
        summary, _ = evaluate_lab(
            functools.partial(LabEnvironment, cfg), MOBILE_AGENTS[name], seeds, workers=args.workers
        )
        rows.append(asdict(summary))
    print(json.dumps({"config": cfg.model_dump(), "results": rows}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="embodied-lab", description="MuJoCo 3-D robotics lab")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sim = argparse.ArgumentParser(add_help=False)
    sim.add_argument("--environment", choices=sorted(ENVIRONMENTS), default="facility")
    sim.add_argument("--seed", type=int, default=0)
    sim.add_argument("--timestep", type=float, default=0.002, help="physics step [s]")
    sim.add_argument("--control-hz", type=float, default=20.0, help="agent decision rate")
    sim.add_argument("--robot-mass", type=float, default=4.0, help="chassis mass [kg]")
    sim.add_argument("--max-time", type=float, default=120.0, help="episode limit [s]")

    server = argparse.ArgumentParser(add_help=False, parents=[sim])
    server.add_argument("--agent", choices=sorted(MOBILE_AGENTS), default="explorer")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int, default=3000)
    server.add_argument("--speed", type=float, default=1.0, help="simulation speed multiplier")
    server.add_argument("--stream-hz", type=float, default=30.0, help="state frames per second")
    server.add_argument("--paused", action="store_true", help="start paused")
    server.add_argument("--log-level", default="info")

    sub = parser.add_subparsers(dest="command", required=True)
    sv = sub.add_parser("serve", parents=[server], help="serve the lab UI and API")
    sv.add_argument("--static-dir", help="built web UI directory (default: web/dist)")
    sv.set_defaults(func=_serve)
    dv = sub.add_parser("dev", parents=[server], help="backend + Vite dev server")
    dv.add_argument("--api-port", type=int, default=8765)
    dv.set_defaults(func=_dev)
    rn = sub.add_parser("run", parents=[sim], help="run one headless episode")
    rn.add_argument("--agent", choices=sorted(MOBILE_AGENTS), default="explorer")
    rn.add_argument("--trajectory", action="store_true", help="include the trajectory")
    rn.set_defaults(func=_run)
    ev = sub.add_parser("evaluate", parents=[sim], help="evaluate agents over many seeds")
    ev.add_argument(
        "--agent", dest="agents", action="append", choices=sorted(MOBILE_AGENTS), required=True
    )
    ev.add_argument("--episodes", type=int, default=10)
    ev.add_argument("--workers", type=int, default=1)
    ev.set_defaults(func=_evaluate)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code: int = args.func(args)
    except (SimulationError, ValidationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
