"""Command-line entry point for the isolated Paper 2 temporal pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .pilot import DEFAULT_CONFIG, finalize_pilot, prepare_pilot, run_praxis_condition


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m co2_rashomon.paper2_temporal",
        description="MHD 24 m common-period temporal-persistence feasibility pilot",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare",
        help="Define common periods, build independent history conditions, and fit baselines.",
    )
    prepare.add_argument("--config", default=str(DEFAULT_CONFIG))

    run_condition = subparsers.add_parser(
        "run-condition",
        help="Run locked depth-3 PRAXIS for one READY training-history condition.",
    )
    run_condition.add_argument("condition")
    run_condition.add_argument("--config", default=str(DEFAULT_CONFIG))

    finalize = subparsers.add_parser(
        "finalize",
        help="Create aligned persistence analyses, diagnostics, report, and final freeze audit.",
    )
    finalize.add_argument("--config", default=str(DEFAULT_CONFIG))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "prepare":
        result = prepare_pilot(args.config)
    elif args.command == "run-condition":
        result = run_praxis_condition(args.condition, args.config)
    elif args.command == "finalize":
        result = finalize_pilot(args.config)
    else:  # pragma: no cover - argparse enforces the command choices.
        raise AssertionError(f"Unhandled command: {args.command}")
    print(json.dumps(result, indent=2, sort_keys=True, default=_json_default))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
