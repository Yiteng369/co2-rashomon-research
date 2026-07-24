"""Typed configuration loading and validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .errors import ConfigurationError


@dataclass(frozen=True)
class ProjectConfig:
    name: str = "co2-rashomon-pilot"
    random_seed: int = 42
    output_dir: Path = Path("results/pilot")


@dataclass(frozen=True)
class DataConfig:
    path: Path
    frequency: str = "daily"
    timestamp_column: str = "timestamp"
    co2_column: str = "co2"
    station_column: str | None = "station_id"
    station_id: str | None = None
    is_imputed_column: str | None = "is_imputed"
    valid_hours_column: str | None = "valid_hours"
    coverage_ratio_column: str | None = None
    intake_height_column: str | None = None
    expected_intake_height: float | None = None
    quality_column: str | None = None
    accepted_quality_values: tuple[Any, ...] = ()
    min_valid_hours: int = 18
    interpolation_method: str = "forward"
    max_interpolation_gap_days: int = 7


@dataclass(frozen=True)
class FeatureConfig:
    lags: tuple[int, ...] = (0, 1, 2, 6, 13, 29)
    change_lags: tuple[int, ...] = (1, 3, 7, 14)
    rolling_windows: tuple[int, ...] = (3, 7, 14, 30)
    slope_windows: tuple[int, ...] = (7, 30)
    include_calendar: bool = True
    include_quality: bool = True


@dataclass(frozen=True)
class TargetConfig:
    method: str = "zero"


@dataclass(frozen=True)
class SplitConfig:
    train_fraction: float = 0.60
    validation_fraction: float = 0.20
    test_fraction: float = 0.20
    purge_gap_days: int = 30


@dataclass(frozen=True)
class BinarizationConfig:
    method: str = "quantile"
    quantiles: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)


@dataclass(frozen=True)
class BaselineConfig:
    random_forest_trees: int = 300


@dataclass(frozen=True)
class PraxisConfig:
    enabled: bool = True
    depth: int = 3
    lambda_reg: float = 0.01
    epsilon: float = 0.03
    lookahead_k: int = 1
    key_mode: str = "hash"
    max_extracted_trees: int = 20_000

    @property
    def max_evaluated_trees(self) -> int:
        """Backward-compatible alias for pre-smoke callers."""

        return self.max_extracted_trees


@dataclass(frozen=True)
class AnalysisConfig:
    instability_threshold: float = 0.50
    run_mode: str = "smoke"


@dataclass(frozen=True)
class ExperimentConfig:
    project: ProjectConfig
    data: DataConfig
    features: FeatureConfig = field(default_factory=FeatureConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    binarization: BinarizationConfig = field(default_factory=BinarizationConfig)
    baselines: BaselineConfig = field(default_factory=BaselineConfig)
    praxis: PraxisConfig = field(default_factory=PraxisConfig)
    analysis: AnalysisConfig = field(default_factory=AnalysisConfig)

    def as_serializable_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["project"]["output_dir"] = str(self.project.output_dir)
        result["data"]["path"] = str(self.data.path)
        return result


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigurationError(f"Configuration section '{name}' must be a mapping.")
    return value


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_config(path: str | Path) -> ExperimentConfig:
    """Load YAML configuration, resolve paths, and validate all invariants."""

    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise ConfigurationError(f"Configuration file does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise ConfigurationError("The YAML document root must be a mapping.")

    base_dir = config_path.parent
    project_raw = _section(raw, "project")
    data_raw = _section(raw, "data")
    if "path" not in data_raw:
        raise ConfigurationError("data.path is required.")

    project = ProjectConfig(
        name=str(project_raw.get("name", "co2-rashomon-pilot")),
        random_seed=int(project_raw.get("random_seed", 42)),
        output_dir=_resolve_path(project_raw.get("output_dir", "../results/pilot"), base_dir),
    )
    data = DataConfig(
        path=_resolve_path(data_raw["path"], base_dir),
        frequency=str(data_raw.get("frequency", "daily")).lower(),
        timestamp_column=str(data_raw.get("timestamp_column", "timestamp")),
        co2_column=str(data_raw.get("co2_column", "co2")),
        station_column=data_raw.get("station_column", "station_id"),
        station_id=None if data_raw.get("station_id") is None else str(data_raw["station_id"]),
        is_imputed_column=data_raw.get("is_imputed_column", "is_imputed"),
        valid_hours_column=data_raw.get("valid_hours_column", "valid_hours"),
        coverage_ratio_column=data_raw.get("coverage_ratio_column"),
        intake_height_column=data_raw.get("intake_height_column"),
        expected_intake_height=(
            None
            if data_raw.get("expected_intake_height") is None
            else float(data_raw["expected_intake_height"])
        ),
        quality_column=data_raw.get("quality_column"),
        accepted_quality_values=tuple(data_raw.get("accepted_quality_values", [])),
        min_valid_hours=int(data_raw.get("min_valid_hours", 18)),
        interpolation_method=str(data_raw.get("interpolation_method", "forward")).lower(),
        max_interpolation_gap_days=int(data_raw.get("max_interpolation_gap_days", 7)),
    )

    features_raw = _section(raw, "features")
    features = FeatureConfig(
        lags=tuple(int(v) for v in features_raw.get("lags", FeatureConfig.lags)),
        change_lags=tuple(int(v) for v in features_raw.get("change_lags", FeatureConfig.change_lags)),
        rolling_windows=tuple(
            int(v) for v in features_raw.get("rolling_windows", FeatureConfig.rolling_windows)
        ),
        slope_windows=tuple(
            int(v) for v in features_raw.get("slope_windows", FeatureConfig.slope_windows)
        ),
        include_calendar=bool(features_raw.get("include_calendar", True)),
        include_quality=bool(features_raw.get("include_quality", True)),
    )
    target = TargetConfig(method=str(_section(raw, "target").get("method", "zero")).lower())

    split_raw = _section(raw, "split")
    split = SplitConfig(
        train_fraction=float(split_raw.get("train_fraction", 0.60)),
        validation_fraction=float(split_raw.get("validation_fraction", 0.20)),
        test_fraction=float(split_raw.get("test_fraction", 0.20)),
        purge_gap_days=int(split_raw.get("purge_gap_days", 30)),
    )
    bin_raw = _section(raw, "binarization")
    binarization = BinarizationConfig(
        method=str(bin_raw.get("method", "quantile")).lower(),
        quantiles=tuple(float(v) for v in bin_raw.get("quantiles", (0.2, 0.4, 0.6, 0.8))),
    )
    baseline_raw = _section(raw, "baselines")
    baselines = BaselineConfig(
        random_forest_trees=int(baseline_raw.get("random_forest_trees", 300))
    )
    praxis_raw = _section(raw, "praxis")
    if (
        "max_extracted_trees" in praxis_raw
        and "max_evaluated_trees" in praxis_raw
        and int(praxis_raw["max_extracted_trees"]) != int(praxis_raw["max_evaluated_trees"])
    ):
        raise ConfigurationError(
            "praxis.max_extracted_trees and legacy max_evaluated_trees disagree."
        )
    praxis = PraxisConfig(
        enabled=bool(praxis_raw.get("enabled", True)),
        depth=int(praxis_raw.get("depth", 3)),
        lambda_reg=float(praxis_raw.get("lambda_reg", 0.01)),
        epsilon=float(praxis_raw.get("epsilon", 0.03)),
        lookahead_k=int(praxis_raw.get("lookahead_k", 1)),
        key_mode=str(praxis_raw.get("key_mode", "hash")),
        max_extracted_trees=int(
            praxis_raw.get(
                "max_extracted_trees", praxis_raw.get("max_evaluated_trees", 20_000)
            )
        ),
    )
    analysis_raw = _section(raw, "analysis")
    analysis = AnalysisConfig(
        instability_threshold=float(analysis_raw.get("instability_threshold", 0.50)),
        run_mode=str(analysis_raw.get("run_mode", "smoke")).lower(),
    )

    config = ExperimentConfig(
        project=project,
        data=data,
        features=features,
        target=target,
        split=split,
        binarization=binarization,
        baselines=baselines,
        praxis=praxis,
        analysis=analysis,
    )
    validate_config(config)
    return config


def validate_config(config: ExperimentConfig) -> None:
    """Validate assumptions that affect scientific correctness."""

    if config.data.frequency not in {"daily", "hourly"}:
        raise ConfigurationError("data.frequency must be 'daily' or 'hourly'.")
    if config.data.interpolation_method not in {"none", "forward"}:
        raise ConfigurationError(
            "data.interpolation_method must be 'none' or 'forward'. "
            "Non-causal interpolation is intentionally unsupported."
        )
    if config.data.max_interpolation_gap_days < 0:
        raise ConfigurationError("max_interpolation_gap_days must be non-negative.")
    if config.data.min_valid_hours not in range(1, 25):
        raise ConfigurationError("min_valid_hours must be between 1 and 24.")
    fractions = (
        config.split.train_fraction,
        config.split.validation_fraction,
        config.split.test_fraction,
    )
    if any(value <= 0 for value in fractions) or abs(sum(fractions) - 1.0) > 1e-9:
        raise ConfigurationError("Train, validation, and test fractions must be positive and sum to 1.")
    if config.split.purge_gap_days < 0:
        raise ConfigurationError("purge_gap_days must be non-negative.")
    if config.target.method not in {"zero", "training_median"}:
        raise ConfigurationError("target.method must be 'zero' or 'training_median'.")
    if config.binarization.method != "quantile":
        raise ConfigurationError(
            "Only leakage-safe training quantile binarization is currently implemented."
        )
    if not config.binarization.quantiles or any(
        not 0 < quantile < 1 for quantile in config.binarization.quantiles
    ):
        raise ConfigurationError("All binarization quantiles must lie strictly between 0 and 1.")
    if config.praxis.depth < 1:
        raise ConfigurationError("praxis.depth must be at least 1.")
    if not 0 <= config.praxis.lookahead_k < config.praxis.depth:
        raise ConfigurationError("praxis.lookahead_k must be in [0, depth - 1].")
    if config.praxis.lambda_reg < 0 or config.praxis.epsilon < 0:
        raise ConfigurationError("PRAXIS lambda and epsilon must be non-negative.")
    if config.praxis.max_extracted_trees < 1:
        raise ConfigurationError("praxis.max_extracted_trees must be positive.")
    if not 0 <= config.analysis.instability_threshold <= 1:
        raise ConfigurationError("analysis.instability_threshold must lie in [0, 1].")
    if config.analysis.run_mode not in {
        "smoke",
        "controlled",
        "formal",
        "formal_full",
        "mhd24_strict",
        "mhd24_formal",
        "pallas",
        "pallas_strict_qc",
    }:
        raise ConfigurationError(
            "analysis.run_mode must be 'smoke', 'controlled', 'formal', 'formal_full', "
            "'mhd24_strict', 'mhd24_formal', 'pallas', or 'pallas_strict_qc'."
        )
