# CO₂ Rashomon Research

This repository contains a reproducible research pipeline for studying
predictive multiplicity in atmospheric CO₂ time-series forecasting. The first
study asks a focused question:

> When sparse decision trees have nearly equivalent overall performance, on
> which test dates does the predicted direction of next-day CO₂ change depend
> on the particular near-optimal model selected?

The project includes data preparation, causal time-series features, strictly
chronological data splits, training-only feature binarization, baseline
classifiers, an adapter for the official PRAXIS implementation, empirical
functional deduplication, point-level instability analysis, reproducibility
audits, and visualization.

Raw and processed observations, generated outputs, virtual environments, and
large intermediate artefacts are intentionally excluded from Git. The tracked
code never fabricates experimental data or manuscript results.

## Current scientific status

The experimental evidence for Paper 1 is frozen with the following conclusions:

- `SUBSTANTIAL CROSS-STATION REPLICATION`
- `ROBUST TO STRICT QC`

The main evidence consists of:

- Mace Head (MHD) 15 m: the complete study-defined eligible set at
  `epsilon=0.03` contains 9,542 trees and 920 empirical prediction functions.
- Mace Head (MHD) 24 m: the complete study-defined eligible set contains 5,978
  trees and 840 empirical prediction functions.
- Pallas (PAL) 12 m: 10,000 deterministically distributed trees were extracted
  from 13,839 eligible trees, producing 2,171 empirical prediction functions.
- Pallas strict-QC sensitivity: after excluding all `U` observations, the main
  predictive-multiplicity conclusion remained robust.

Across MHD 15 m, MHD 24 m, and Pallas, approximately 36% to 43% of test dates
had function-weighted instability greater than 0.50. These conclusions apply
within the class of depth-3 sparse decision trees and must not be generalized
to all CO₂ stations or all possible model classes.

The publication-safe freeze record is stored in
[`manifests/paper1_freeze.yaml`](manifests/paper1_freeze.yaml).

## Research definition

The primary task predicts the direction of next-day CO₂ change:

\[
y_t = \mathbb{1}[c_{t+1}-c_t>\tau]
\]

The default setting is `target.method: zero`, so \(\tau=0\). The alternative
`training_median` setting estimates the threshold from training-period target
changes only.

The frozen primary PRAXIS settings are:

- maximum depth: `depth=3`
- leaf regularization: `lambda_reg=0.01`
- primary Rashomon tolerance: `epsilon=0.03`
- strict sensitivity tolerance: `epsilon=0.01`
- random seed: `42`

For test point \(i\), let \(p_i\) be the proportion of models in the Rashomon
set that predict the positive class. Point-level instability is defined as:

\[
U_i=4p_i(1-p_i)
\]

`U=0` means all models agree, while `U=1` means the positive and negative
predictions are evenly split. The software reports both equal weighting over
tree structures and equal weighting over empirically distinct prediction
functions. Function weighting is the primary analysis.

## Repository structure

```text
configs/                 Experiment configurations
data/raw/                Local raw data (ignored by Git)
data/interim/            Intermediate data (ignored by Git)
data/processed/          Processed data (ignored by Git)
manifests/               Publication-safe reproducibility records
outputs/                 Generated experiment artefacts (ignored by Git)
results/                 Generated pilot results (ignored by Git)
src/co2_rashomon/
  data.py                Single-station ingestion, QC, and daily aggregation
  features.py            Lags, changes, rolling statistics, slopes, and metadata
  splitting.py           Chronological 60/20/20 split with purge gaps
  binarization.py        Training-only quantile binarization
  baselines.py           Majority, persistence, logistic, CART, and RF baselines
  praxis_adapter.py      Validated adapter for the official tree-praxis API
  instability.py         Functional deduplication and point-level instability
  visualization.py       Timelines, distributions, and diagnostic plots
  pipeline.py            End-to-end single-series pipeline
tests/                   Unit, integration, and experiment-lock tests
.github/workflows/       GitHub Actions test workflow
```

## 1. Installation

Create an isolated environment from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Select `.venv` as the Python interpreter in VS Code, then run:

```bash
pytest
```

Install the validated PRAXIS version for Rashomon-set experiments:

```bash
python -m pip install -e ".[dev,praxis]"
co2-rashomon inspect-praxis
```

The project pins `tree-praxis==0.0.30`. The package is installed as
`tree-praxis` and imported in Python as `praxis`. The adapter uses the validated
`PRAXIS.fit`, `count_trees_within_mult`, `get_tree_objective`, and
`get_predictions` interfaces. It raises explicit compatibility errors when a
required method is unavailable.

Official references:

- [PRAXIS GitHub repository](https://github.com/zakk-h/PRAXIS)
- [PRAXIS paper on OpenReview](https://openreview.net/forum?id=sBOOIldhl0)

If a compatible PyPI wheel is unavailable, install PRAXIS from source in the
Git-ignored `external/` directory:

```bash
git clone https://github.com/zakk-h/PRAXIS.git external/PRAXIS
python -m pip install -e external/PRAXIS
co2-rashomon inspect-praxis
```

## 2. Preparing a single-station dataset

Copy the example configuration and keep real observations under `data/raw/`:

```bash
cp configs/pilot.example.yaml configs/pilot.yaml
```

The default configuration reads `data/raw/pilot_station.csv`. A daily CSV must
contain at least:

```text
timestamp,co2
2018-01-01,406.21
2018-01-02,406.48
```

The recommended schema preserves provenance and quality fields:

```text
timestamp,station_id,co2,valid_hours,is_imputed
2018-01-01,PILOT,406.21,24,false
2018-01-02,PILOT,406.48,23,false
```

Configure all column mappings in `configs/pilot.yaml`. For a multi-station CSV,
set both `station_column` and `station_id`. If `valid_hours` is unavailable, a
non-missing daily observation is provisionally treated as having 24 valid
hours; this assumption must be disclosed in any scientific report.

For hourly observations, set `frequency: hourly`. The pipeline can apply the
configured source QC rule before aggregating by UTC day and calculating valid
hour counts. If `quality_column` is configured, `accepted_quality_values` must
also be provided.

## 3. Leakage controls

The pipeline enforces the following safeguards:

1. Every feature uses information available at time \(t\) or earlier.
2. Missing-data handling supports `none` or bounded causal forward filling;
   bidirectional interpolation using future observations is not available.
3. Data are split chronologically into 60% training, 20% validation, and 20%
   test partitions, with a default 30-day purge at both boundaries.
4. Target thresholds are fitted using the training partition only.
5. Continuous-feature binarization thresholds are fitted using training
   quantiles and then applied unchanged to validation and test data.
6. Samples whose target date has `is_imputed=true` are excluded before
   splitting. Input windows may contain imputed values only when explicitly
   allowed and recorded by quality features.
7. Training, validation, and test data are never randomly shuffled. All random
   models and extraction procedures use fixed seeds.
8. Calendar gaps break lag and rolling windows; features are never constructed
   across missing periods.

## 4. Core workflows

### Generic station screening

Use the read-only screening command when multiple candidate files are present:

```bash
co2-rashomon screen-stations configs/station_screening.yaml
```

This command does not aggregate, interpolate, sort, or deduplicate source
observations. An incompatible hourly file is reported as `NOT READY` rather
than silently converted to daily data.

### MHD primary daily series

Run the explicitly configured single-height preparation:

```bash
co2-rashomon prepare-mhd-daily configs/mhd_daily.yaml
```

The command audits the 15 m and 24 m records separately and applies the locked
height-selection rule. It retains `Flag=O`, requires at least 18 valid hours per
UTC day, calculates an arithmetic daily mean, does not interpolate missing
dates, and never combines heights.

### MHD alternative-series replication

After freezing the 15 m result, run the independent 24 m series:

```bash
co2-rashomon prepare-mhd-alternative-daily configs/mhd_24m_daily.yaml
co2-rashomon run configs/mhd_24m_praxis_epsilon001.yaml --skip-praxis
co2-rashomon run configs/mhd_24m_praxis_epsilon001.yaml
co2-rashomon run configs/mhd_24m_praxis_epsilon003.yaml
co2-rashomon summarize-mhd-24m
```

The second tolerance run locks the daily data, supervised dates, labels,
original features, binary thresholds, and matrices from the strict run; only
`epsilon` changes. The 15 m and 24 m series are neither stitched nor calibrated.
Because height, period, instrumentation, and missingness vary jointly, this is
an alternative single-height series replication rather than an isolated causal
test of measurement height.

### Generic pilot execution

Validate a configuration:

```bash
co2-rashomon validate-config configs/pilot.yaml
```

Run data preparation, feature construction, and baselines without PRAXIS:

```bash
co2-rashomon run configs/pilot.yaml --skip-praxis
```

Run the complete pipeline after installing PRAXIS:

```bash
co2-rashomon run configs/pilot.yaml
```

The equivalent module entry point is:

```bash
python -m co2_rashomon run configs/pilot.yaml
```

## 5. Generated outputs

The generic pilot writes to `results/pilot/` by default:

```text
data/
  prepared_daily.csv
  features_train.csv
  features_validation.csv
  features_test.csv
  binary_train.csv
  binary_validation.csv
  binary_test.csv
tables/
  model_performance.csv
  evaluated_trees.csv
  functional_groups.csv
  point_instability_tree_weighted.csv
  point_instability_functional.csv
figures/
  functional_instability_timeline.png
  instability_histogram.png
  instability_drivers.png
metadata/
  resolved_config.yaml
  environment.json
  data_summary.json
  split_summary.json
  binarization_manifest.json
  praxis_summary.json
  run_summary.json
```

`point_instability_functional.csv` is the primary point-level analysis table.
Models are empirically functionally equivalent when their prediction vectors
match on the finite evaluation sample used by the experiment. Deduplication
does not inspect test labels and therefore does not select models using test
outcomes. This empirical equivalence is not a proof of mathematical equality
over the entire binary feature space.

Routine pilot runs use reproducible extraction when the eligible tree count
exceeds the configured limit. Formal experiments use deterministic,
index-distributed extraction across the eligible enumeration. Every run records
the PRAXIS internal set, the study-defined formal eligible set, and the models
actually extracted so that a subset is never reported as complete.

## 6. Independent-station eligibility: CRP and MLH

After freezing the two MHD series, the project preregistered an eligibility
assessment for CRP 14 m and MLH 5 m. The exact ICOS object metadata identify
`R`, `U`, and `O` as good flags; the ATC definition of `U` indicates data
accepted before manual quality control. Both stations were therefore classified
as `VERIFIED USABLE`, with the pre-manual-QC limitation retained explicitly.

Run the screening and readiness workflow with:

```bash
co2-rashomon screen-second-station configs/second_station_screening.yaml
co2-rashomon run configs/mlh_5m_praxis_epsilon001.yaml --skip-praxis
co2-rashomon finalize-second-station-readiness --output-root outputs/second_station
```

The screening retains a fixed height, non-sentinel numeric observations, at
least 18 unique UTC hours per day, and daily mean, median, standard deviation,
valid-hour, and coverage information. It does not interpolate, stitch heights,
or bridge gaps.

MLH 5 m was selected using the preregistered data-only criteria, but its final
training, validation, and test sizes were 321, 77, and 98. Because validation
and test did not meet the minimum of 100 samples per partition, the workflow
stopped before PRAXIS. The correct status is:

`REPLICATED ACROSS TWO MHD SERIES; CROSS-STATION REPLICATION NOT EVALUABLE UNDER THE PREREGISTERED SAMPLE-SIZE CRITERION`

The two MLH PRAXIS configurations remain as locked future specifications and
must not be run unless a documented change in data availability or the research
protocol justifies reevaluation.

## 7. External-station screening: CBW, PAL, and ZSF

The project then preregistered Cabauw 127 m, Pallas 12 m, and Zugspitze 3 m as
external candidates using current ICOS European ObsPack `2026.2` objects. Each
file was audited for PID, SHA-256, fixed height, product period, hourly
frequency, `WMO CO2 X2019` scale, and `R/U/O` good flags.

Run:

```bash
co2-rashomon screen-external-stations configs/external_station_screening.yaml
```

The command requires an existing preregistration and enforces a fixed height,
at least 18 valid UTC hours per day, arithmetic daily means, no interpolation,
gap-aware feature construction, chronological 60/20/20 splitting, two 30-day
purges, at least 100 samples per partition, both classes in every partition,
and training-only binarization.

Station selection occurs before baseline fitting. Baseline performance,
PRAXIS-set size, predictive instability, and similarity to MHD do not affect
the ranking. Pallas 12 m was selected and classified as `READY WITH CAUTIONS`
before any PRAXIS run.

Raw ICOS/ObsPack NetCDF files and derived outputs remain ignored by Git. The
repository tracks code, configurations, tests, source identifiers, and
checksums; it does not redistribute observations subject to ICOS fair-use
conditions.

## 8. Pallas cross-station replication

The Pallas 12 m primary experiment uses the product-defined `R/U/O` good flags,
at least 18 valid hours per day, no interpolation, and gap-aware temporal
features. Although `U` is an officially usable flag, it denotes observations
accepted before manual quality control. An `R/O`-only sensitivity analysis was
preregistered before inspecting the PRAXIS result.

Run the primary replication in this order:

```bash
co2-rashomon prepare-pallas-daily configs/pallas_daily.yaml
co2-rashomon run configs/pallas_praxis_epsilon001.yaml --skip-praxis
co2-rashomon finalize-pallas-preflight \
  --output-root outputs/pallas \
  --run-root outputs/pallas/praxis_epsilon001
co2-rashomon run configs/pallas_praxis_epsilon001.yaml
co2-rashomon run configs/pallas_praxis_epsilon003.yaml
co2-rashomon summarize-pallas \
  --output-root outputs/pallas \
  --frozen-before-manifest /tmp/pallas_replication_frozen_before.sha256
```

The summary stage calculates daily U-flag context, epsilon sensitivity,
deterministic distributed-index convergence, comparisons with the frozen MHD
results, 2,000-replicate 30-day moving-block bootstrap intervals, and checksum
verification of protected artefacts.

The frozen classification is `SUBSTANTIAL CROSS-STATION REPLICATION`:

- `epsilon=0.01`: all 64 eligible trees were extracted, producing 27 empirical
  prediction functions.
- `epsilon=0.03`: 10,000 deterministic distributed indices were extracted from
  13,839 eligible trees, producing 2,171 empirical prediction functions.

The `epsilon=0.03` result is a deterministic subset and must not be interpreted
as a uniform probability distribution over the complete eligible set.

### Strict-QC sensitivity

Run the preregistered strict-QC analysis in this order:

```bash
co2-rashomon audit-pallas-primary-freeze
co2-rashomon prepare-pallas-strict-qc-daily configs/pallas_strict_qc_daily.yaml
co2-rashomon run configs/pallas_strict_qc_praxis_epsilon001.yaml --skip-praxis
co2-rashomon finalize-pallas-strict-qc-preflight
co2-rashomon run configs/pallas_strict_qc_praxis_epsilon001.yaml
co2-rashomon run configs/pallas_strict_qc_praxis_epsilon003.yaml
co2-rashomon summarize-pallas-strict-qc
```

The strict daily series excludes all 1,847 `U` hourly observations and retains
78 fewer days than the primary series. Training, validation, and test still
contain 3,091, 1,000, and 1,001 samples.

- `epsilon=0.01`: all 70 eligible trees were extracted, producing 32 empirical
  prediction functions.
- `epsilon=0.03`: 10,000 deterministic distributed indices were extracted from
  10,081 eligible trees, producing 2,017 empirical prediction functions.

Across 938 common test dates, primary and strict-QC instability had a Spearman
correlation of 0.9816; majority predictions agreed on 97.01% of dates, and the
Jaccard index for dates with `U>0.50` was 0.8886. The frozen classification is
`ROBUST TO STRICT QC`.

The strict `epsilon=0.03` result remains a deterministic subset missing 81
eligible trees and must not be described as complete.

## 9. Reproducibility and scientific limitations

Key safeguards and limitations are:

- The formal eligible bound used by the study is recorded separately from the
  wider PRAXIS internal bound.
- MHD 15 m and 24 m are independent single-height series with no valid
  `Flag=O` temporal overlap. Height, period, instrumentation, calibration, and
  missingness vary jointly, so differences cannot be attributed solely to
  measurement height.
- Pallas primary and strict-QC `epsilon=0.03` results are deterministic
  distributed subsets, not uniform samples from the complete eligible sets.
- Structural multiplicity is distinguished from empirical functional
  multiplicity. Counting tree structures alone can overstate the effective
  diversity of predictions.
- Predictive instability is associated with prediction error but does not cause
  it. Stable incorrect and unstable incorrect dates are reported separately.
- Conclusions are limited to the evaluated station series, target definition,
  feature construction, and sparse decision-tree model class.
- The PRAXIS API exposes path representations rather than a second independent
  tree-object interface. Distributed path reconstruction checks are therefore
  used to verify adapter predictions.

Detailed experiment outputs remain local under `outputs/`. The tracked
[`manifests/paper1_freeze.yaml`](manifests/paper1_freeze.yaml) records source
identifiers, checksums, extraction completeness, and the hashes of the detailed
local freeze manifests.

## 10. Data and repository policy

The following content is excluded from version control:

- `data/raw/`
- `data/interim/`
- `data/processed/`
- `outputs/`
- `results/`
- `work/`
- `.venv/`
- local credentials and environment files

Only directory placeholders are tracked. Before reproducing the experiments,
obtain the source products from their official providers, follow the applicable
fair-use and citation requirements, verify the checksums in the tracked
configuration and manifest files, and generate derived artefacts locally.

This repository is currently private. Add an appropriate software license and
complete the data-citation review before making it public.
