from __future__ import annotations

from pathlib import Path

import yaml

from co2_rashomon.config import load_config
from co2_rashomon.pipeline import run_pilot


def test_end_to_end_pipeline_without_optional_praxis(pilot_csv: Path, tmp_path: Path) -> None:
    output_dir = tmp_path / "results"
    config_path = tmp_path / "pilot.yaml"
    config = {
        "project": {"random_seed": 7, "output_dir": str(output_dir)},
        "data": {
            "path": str(pilot_csv),
            "frequency": "daily",
            "timestamp_column": "timestamp",
            "co2_column": "co2",
            "station_column": "station_id",
            "station_id": "TEST",
            "is_imputed_column": "is_imputed",
            "valid_hours_column": "valid_hours",
            "interpolation_method": "forward",
            "max_interpolation_gap_days": 7,
        },
        "baselines": {"random_forest_trees": 20},
        "praxis": {"enabled": True, "depth": 3, "lambda_reg": 0.01, "epsilon": 0.03},
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    summary = run_pilot(load_config(config_path), skip_praxis=True)
    assert summary["status"] == "baselines_complete"
    assert summary["praxis_status"] == "skipped"
    assert (output_dir / "tables" / "model_performance.csv").exists()
    assert (output_dir / "metadata" / "binarization_manifest.json").exists()
    assert (output_dir / "data" / "features_test.csv").exists()
    assert (output_dir / "baseline_results.csv").exists()
    assert (output_dir / "data_audit.json").exists()
    assert (output_dir / "pipeline_summary.json").exists()
