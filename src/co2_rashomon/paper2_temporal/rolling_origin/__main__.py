"""CLI for MHD 24 m rolling-origin preparation and locked PRAXIS runs."""

from __future__ import annotations

import argparse
import json

from .preparation import DEFAULT_CONFIG, prepare_rolling_origins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--run-origin")
    execution.add_argument("--run-all", action="store_true")
    execution.add_argument("--aggregate-praxis", action="store_true")
    parser.add_argument("--reuse-verified", action="store_true")
    args = parser.parse_args()
    if args.run_origin or args.run_all or args.aggregate_praxis:
        from .praxis import aggregate_completed_runs, run_all, run_origin

        if args.run_origin:
            summary = run_origin(args.run_origin, args.config)
        elif args.run_all:
            summary = run_all(args.config, reuse_verified=args.reuse_verified)
        else:
            summary = aggregate_completed_runs(args.config)
        print(json.dumps(summary, indent=2, sort_keys=True, default=str))
        return
    summary = prepare_rolling_origins(args.config)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "candidate_origin_count": summary["candidate_origin_count"],
                "ready_origin_count": summary["ready_origin_count"],
                "excluded_origin_count": summary["excluded_origin_count"],
                "ready_origin_ids": summary["ready_origin_ids"],
                "praxis_executed": summary["praxis_executed"],
                "preparation_aggregate_sha256": summary["preparation_aggregate_sha256"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
