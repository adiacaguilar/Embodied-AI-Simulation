"""Command-line entry point: ``embodied-sim``."""

from __future__ import annotations

import argparse
import functools
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict

from pydantic import ValidationError

from embodied_sim import __version__
from embodied_sim.agents import AGENTS
from embodied_sim.errors import SimulationError
from embodied_sim.gridworld import LAYOUTS, GridWorld, GridWorldConfig
from embodied_sim.rollout import evaluate


def _config(args: argparse.Namespace) -> GridWorldConfig:
    return GridWorldConfig(
        height=args.size,
        width=args.size,
        obstacle_density=args.density,
        slip_probability=args.slip,
        max_steps=args.max_steps,
        view_radius=args.view_radius,
    )


def _world(args: argparse.Namespace) -> GridWorld:
    layout = LAYOUTS[args.layout] if args.layout else None
    return GridWorld(_config(args), layout=layout)


def _evaluate(args: argparse.Namespace) -> int:
    cfg = _world(args).config
    seeds = list(range(args.seed, args.seed + args.episodes))
    rows = []
    for name in args.agent:
        factory = functools.partial(
            GridWorld, cfg, layout=LAYOUTS[args.layout] if args.layout else None
        )
        summary, _ = evaluate(factory, AGENTS[name], seeds, workers=args.workers)
        rows.append(asdict(summary))
    print(json.dumps({"config": cfg.model_dump(), "results": rows}, indent=2))
    return 0


def _render(args: argparse.Namespace) -> int:
    env = _world(args)
    env.reset(seed=args.seed)
    print(env.render())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="embodied-sim", description="Grid-world experiments")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--size", type=int, default=10)
    common.add_argument("--density", type=float, default=0.2)
    common.add_argument("--slip", type=float, default=0.0)
    common.add_argument("--max-steps", type=int, default=200)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--view-radius", type=int, help="enable partial observability")
    common.add_argument("--layout", choices=sorted(LAYOUTS), help="use a built-in map")
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("evaluate", parents=[common], help="compare agents over many seeds")
    ev.add_argument("--agent", action="append", choices=sorted(AGENTS), required=True)
    ev.add_argument("--episodes", type=int, default=50)
    ev.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    ev.set_defaults(func=_evaluate)
    rd = sub.add_parser("render", parents=[common], help="print the map for a seed")
    rd.set_defaults(func=_render)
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
