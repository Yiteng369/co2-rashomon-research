"""Command-line interface for VS Code terminals and CI."""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .errors import ConfigurationError, DataValidationError, PraxisUnavailableError
from .praxis_adapter import inspect_praxis_installation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="co2-rashomon")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config", help="Validate a YAML configuration.")
    validate.add_argument("config")

    run = subparsers.add_parser("run", help="Run the single-station pilot.")
    run.add_argument("config")
    run.add_argument(
        "--skip-praxis",
        action="store_true",
        help="Run preprocessing and baselines without the optional PRAXIS dependency.",
    )

    subparsers.add_parser("inspect-praxis", help="Report optional PRAXIS installation status.")
    screening = subparsers.add_parser(
        "screen-stations", help="Audit configured station source files without modifying them."
    )
    screening.add_argument("config")
    mhd = subparsers.add_parser(
        "prepare-mhd-daily", help="Compare MHD heights and prepare one daily pilot series."
    )
    mhd.add_argument("config")
    mhd_alternative = subparsers.add_parser(
        "prepare-mhd-alternative-daily",
        help="Prepare one explicitly selected MHD height as an independent daily series.",
    )
    mhd_alternative.add_argument("config")
    mhd_summary = subparsers.add_parser(
        "summarize-mhd-24m",
        help="Finalize epsilon and frozen-series comparisons for the MHD 24 m replication.",
    )
    mhd_summary.add_argument("--output-root", default="outputs/mhd_24m")
    mhd_summary.add_argument(
        "--frozen-15m-output", default="outputs/praxis_formal_full"
    )
    second_station = subparsers.add_parser(
        "screen-second-station",
        help="Verify CRP/MLH flag semantics, screen candidates, and preregister one station.",
    )
    second_station.add_argument("config")
    finalize_second = subparsers.add_parser(
        "finalize-second-station-readiness",
        help="Record the baseline readiness stopping decision without running PRAXIS.",
    )
    finalize_second.add_argument("--output-root", default="outputs/second_station")
    external_station = subparsers.add_parser(
        "screen-external-stations",
        help="Screen the locked Cabauw/Pallas/Zugspitze candidates and stop before PRAXIS.",
    )
    external_station.add_argument("config")
    pallas_daily = subparsers.add_parser(
        "prepare-pallas-daily",
        help="Reconstruct and freeze the selected PAL 12 m primary daily series.",
    )
    pallas_daily.add_argument("config")
    pallas_preflight = subparsers.add_parser(
        "finalize-pallas-preflight",
        help="Apply the locked Pallas non-performance stopping gate before PRAXIS.",
    )
    pallas_preflight.add_argument("--output-root", default="outputs/pallas")
    pallas_preflight.add_argument(
        "--run-root", default="outputs/pallas/praxis_epsilon001"
    )
    pallas_summary = subparsers.add_parser(
        "summarize-pallas",
        help="Finalize the frozen Pallas analyses without running strict-QC sensitivity.",
    )
    pallas_summary.add_argument("--output-root", default="outputs/pallas")
    pallas_summary.add_argument(
        "--frozen-before-manifest",
        default="/tmp/pallas_replication_frozen_before.sha256",
    )
    strict_freeze = subparsers.add_parser(
        "audit-pallas-primary-freeze",
        help="Verify the frozen primary Pallas result before strict-QC sensitivity.",
    )
    strict_freeze.add_argument("--output-root", default="outputs/pallas_strict_qc")
    strict_freeze.add_argument("--primary-root", default="outputs/pallas")
    strict_daily = subparsers.add_parser(
        "prepare-pallas-strict-qc-daily",
        help="Prepare the preregistered PAL 12 m R/O-only daily sensitivity series.",
    )
    strict_daily.add_argument("config")
    strict_preflight = subparsers.add_parser(
        "finalize-pallas-strict-qc-preflight",
        help="Apply the preregistered strict-QC readiness gate before PRAXIS.",
    )
    strict_preflight.add_argument("--output-root", default="outputs/pallas_strict_qc")
    strict_preflight.add_argument(
        "--run-root", default="outputs/pallas_strict_qc/praxis_epsilon001"
    )
    strict_summary = subparsers.add_parser(
        "summarize-pallas-strict-qc",
        help="Compare the strict R/O-only sensitivity with frozen primary Pallas.",
    )
    strict_summary.add_argument("--output-root", default="outputs/pallas_strict_qc")
    strict_summary.add_argument("--primary-root", default="outputs/pallas")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "inspect-praxis":
            print(json.dumps(inspect_praxis_installation(), indent=2, sort_keys=True))
            return 0
        if args.command == "screen-stations":
            from .station_screening import run_station_screening

            audits = run_station_screening(args.config)
            print(json.dumps({"stations_audited": len(audits)}, indent=2))
            return 0
        if args.command == "prepare-mhd-daily":
            from .mhd_daily import run_mhd_daily_preparation

            print(json.dumps(run_mhd_daily_preparation(args.config), indent=2, sort_keys=True))
            return 0
        if args.command == "prepare-mhd-alternative-daily":
            from .mhd_daily import run_mhd_alternative_daily_preparation

            print(
                json.dumps(
                    run_mhd_alternative_daily_preparation(args.config),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "summarize-mhd-24m":
            from .mhd_24m import finalize_mhd_24m_replication

            print(
                json.dumps(
                    finalize_mhd_24m_replication(
                        args.output_root, args.frozen_15m_output
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "screen-second-station":
            from .second_station import run_second_station_screening

            print(json.dumps(run_second_station_screening(args.config), indent=2, sort_keys=True))
            return 0
        if args.command == "finalize-second-station-readiness":
            from .second_station import finalize_second_station_readiness

            print(
                json.dumps(
                    finalize_second_station_readiness(args.output_root),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "screen-external-stations":
            from .external_station import run_external_station_screening

            print(
                json.dumps(
                    run_external_station_screening(args.config),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "prepare-pallas-daily":
            from .pallas import run_pallas_daily_preparation

            print(
                json.dumps(
                    run_pallas_daily_preparation(args.config),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "finalize-pallas-preflight":
            from .pallas import finalize_pallas_preflight

            print(
                json.dumps(
                    finalize_pallas_preflight(args.output_root, args.run_root),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "summarize-pallas":
            from .pallas_analysis import finalize_pallas_replication

            print(
                json.dumps(
                    finalize_pallas_replication(
                        args.output_root, args.frozen_before_manifest
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "audit-pallas-primary-freeze":
            from .pallas_strict_qc import audit_primary_pallas_freeze

            print(
                json.dumps(
                    audit_primary_pallas_freeze(args.output_root, args.primary_root),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "prepare-pallas-strict-qc-daily":
            from .pallas_strict_qc import run_strict_qc_daily_preparation

            print(
                json.dumps(
                    run_strict_qc_daily_preparation(args.config),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "finalize-pallas-strict-qc-preflight":
            from .pallas_strict_qc import finalize_strict_qc_preflight

            print(
                json.dumps(
                    finalize_strict_qc_preflight(args.output_root, args.run_root),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "summarize-pallas-strict-qc":
            from .pallas_strict_qc import finalize_strict_qc_sensitivity

            print(
                json.dumps(
                    finalize_strict_qc_sensitivity(
                        args.output_root, args.primary_root
                    ),
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        config = load_config(args.config)
        if args.command == "validate-config":
            print(f"Configuration is valid: {args.config}")
            return 0
        from .pipeline import run_pilot

        summary = run_pilot(config, skip_praxis=args.skip_praxis)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    except (ConfigurationError, DataValidationError, PraxisUnavailableError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
