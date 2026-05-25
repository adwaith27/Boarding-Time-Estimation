# Boarding Time Estimation

A machine learning pipeline that estimates how long passengers take to board trains at German stations. The project covers the full workflow: data loading, feature engineering, preprocessing, model training and evaluation, artifact saving, and operational inference.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Datasets](#datasets)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Running the Pipeline](#running-the-pipeline)
- [Predicting for New Observations](#predicting-for-new-observations)
- [What Was Built and Improved](#what-was-built-and-improved)
- [Modeling Details](#modeling-details)
- [Results](#results)
- [Known Limitations](#known-limitations)

---

## Project Overview

Two completely separate prediction problems are handled in one pipeline:

| Dataset | Rows | Target | Units |
|---|---|---|---|
| Live station observations | 76 | `Boarding Time` | seconds |
| Passenger survey (self-reported) | 167 | `Boarding_Time` | minutes |

The live station data is the operational dataset. The survey data is analyzed separately because it is self-reported, uses different units, and has fundamentally different feature definitions.

---

## Datasets

### `Real time data.csv`
Field observations recorded at **Aachen Hbf** and **Cologne Hbf**. Each row is one boarding event.

| Column | Description |
|---|---|
| `Station` | Station name |
| `Door_position` | Front / Middle / Back |
| `Cluster_behavior` | Queue or Cluster |
| `People Outside` | Passengers waiting to board |
| `People Inside` | Passengers already inside the train |
| `Time for getting out (sec)` | Alighting duration |
| `Time for getting inside (sec)` | Boarding duration (component of target — excluded from models) |
| `Timing` | Peak/non-peak × Working day/Holiday |
| `Alighting Time` | Same as `Time for getting out (sec)` |
| `Boarding Time` | **Target** — equals `Alighting Time + Time for getting inside (sec)` |

> **Leakage note:** `Time for getting inside (sec)` is a direct component of `Boarding Time` and is excluded from all predictive features.

### `df_initial_final.csv`
Cleaned survey responses from 167 passengers. Target is `Boarding_Time` in minutes.
Features include: `Age`, `Gender`, `Mobility_Status`, `Groups`, `Luggage`, `Door_Impact`, `Distance_Impact`, `Crowd_Impact`, `Weather`, `Timings`, `Announcements`, `All-door boarding`, `Stair-elevators`, `Passenger_Speed`, `Mindset`.

---

## Project Structure

```
Boarding Time Estimation/
├── boarding_time_analysis.py   # Main training + evaluation pipeline
├── predict.py                  # Inference script for new observations
├── pyproject.toml              # uv / pip project config and dependencies
├── requirements.txt            # Legacy flat dependency list
├── .python-version             # Pins Python 3.10 for uv
├── Real time data.csv          # Live station dataset
├── df_initial_final.csv        # Survey dataset
├── Analytics Project.ipynb     # Original exploratory notebook (artifact)
└── outputs/
    ├── model_metrics.csv                          # CV metrics for all models
    ├── data_quality_report.txt                    # Data checks + warnings
    ├── live_pre_event_extra_trees.joblib          # Best pre-event model
    ├── live_post_alighting_extra_trees.joblib     # Best post-alighting model
    ├── survey_self_reported_minutes_dummy_median.joblib
    ├── live_pre_event_fitted_predictions.csv
    ├── live_post_alighting_fitted_predictions.csv
    ├── survey_self_reported_minutes_fitted_predictions.csv
    ├── live_pre_event_feature_importance.csv
    ├── live_post_alighting_feature_importance.csv
    └── survey_self_reported_minutes_feature_importance.csv
```

---

## Setup

This project uses [uv](https://github.com/astral-sh/uv) for environment management.

```bash
# Install dependencies and create .venv
uv sync

# The Python interpreter is at:
# .venv/bin/python  (point your IDE here)
```

---

## Running the Pipeline

```bash
uv run python3 boarding_time_analysis.py
```

Optional arguments:

| Argument | Default | Description |
|---|---|---|
| `--live-data` | `Real time data.csv` | Path to live station CSV |
| `--survey-data` | `df_initial_final.csv` | Path to survey CSV |
| `--output-dir` | `outputs` | Directory for all artifacts |
| `--splits` | `5` | KFold splits for cross-validation |
| `--repeats` | `20` | RepeatedKFold repeat count |

---

## Predicting for New Observations

```bash
# Pre-event (before alighting completes)
uv run python3 predict.py outputs/live_pre_event_extra_trees.joblib \
  --features '{"Station": "Aachen Hbf", "Door_position": "Front",
               "Cluster_behavior": "Queue", "People Outside": 15,
               "People Inside": 10, "Timing": "Peak hours & Working days"}'

# Post-alighting (alighting duration already observed)
uv run python3 predict.py outputs/live_post_alighting_extra_trees.joblib \
  --features '{"Station": "Aachen Hbf", "Door_position": "Front",
               "Cluster_behavior": "Queue", "People Outside": 15,
               "People Inside": 10, "Timing": "Peak hours & Working days",
               "Alighting Time": 44}'
```

`total_people` and `people_ratio` are **computed automatically** from `People Outside` and `People Inside` — you do not need to supply them manually.

---

## What Was Built and Improved

### 1. Feature Engineering
Two new features derived from the existing people-count columns:

- `total_people = People Outside + People Inside` — combined crowd size (r = **0.71** with `Boarding Time`)
- `people_ratio = People Outside / (People Inside + 1)` — relative boarding pressure (r = 0.26)

These are computed inside `engineer_live_features()` and are available to all live-data models automatically.

### 2. Ordinal Encoding for Survey Data
Previously all survey categorical columns were one-hot encoded, treating `Low / Medium / High` ratings as unordered. Eleven columns with a natural ordering are now encoded with `OrdinalEncoder`:

`Groups`, `Luggage`, `Mobility_Status`, `Door_Impact`, `Distance_Impact`, `Crowd_Impact`, `Weather`, `Announcements`, `All-door boarding`, `Stair-elevators`, `Passenger_Speed`

The remaining nominal columns (`Gender`, `Timings`, `Mindset`) still use `OneHotEncoder`.

### 3. Log-Space Target Transform
All models are wrapped in `TransformedTargetRegressor(func=log1p, inverse_func=expm1)`. The model fits in log-space (stabilising variance for the right-skewed boarding time distributions) while all metrics (MAE, RMSE, R²) are reported in the original units.

### 4. New Model — HistGradientBoostingRegressor
Added `HistGradientBoostingRegressor` as a fifth candidate alongside Dummy, Ridge, ExtraTrees, and RandomForest. It uses built-in regularisation via `max_leaf_nodes` and `min_samples_leaf`, and is generally the strongest performer on small tabular datasets.

### 5. Fixed Shared Estimator Bug
The original code reused the same estimator instance for both `pre_event` and `post_alighting` specs. Each final fit now uses `sklearn.base.clone()` to create an independent copy, preventing silent cross-contamination of fitted state.

### 6. Fixed Nested Parallelism
Tree estimators previously had `n_jobs=-1` while `cross_validate` also used `n_jobs=-1`, causing nested multiprocessing. Inner estimators now run with `n_jobs=1`; the outer `cross_validate` handles parallelism. The final full-data fit re-enables `n_jobs=-1` on the estimator.

### 7. Fixed OHE min_frequency
`OneHotEncoder(min_frequency=2)` was silently dropping valid rare categories in a 76-row dataset. Changed to `min_frequency=1` so no categories are discarded.

### 8. Baseline-Beat Warning in Report
`data_quality_report.txt` now explicitly warns when no model beats the median baseline (R² < 0), which is the case for all survey models.

### 9. Inference Script (`predict.py`)
A standalone script to load any saved `.joblib` model and predict for a single new observation. Accepts raw feature values as a JSON string; engineered features are computed automatically.

### 10. Project Configuration (`pyproject.toml`)
Added a proper `pyproject.toml` for `uv` with pinned minimum dependency versions, Python version constraint (`>=3.10`), and separated dev dependencies (`jupyter`, `openpyxl`).

---

## Modeling Details

### Preprocessing

**Live data:**
- Numeric features (`People Outside`, `People Inside`, `total_people`, `people_ratio`, `Alighting Time`): median imputation → StandardScaler
- Categorical features (`Station`, `Door_position`, `Cluster_behavior`, `Timing`): most-frequent imputation → OneHotEncoder

**Survey data:**
- Numeric (`Age`): median imputation → StandardScaler
- Ordinal (11 columns): most-frequent imputation → OrdinalEncoder with explicit category order
- Nominal (`Gender`, `Timings`, `Mindset`): most-frequent imputation → OneHotEncoder

### Cross-Validation
`RepeatedKFold(n_splits=5, n_repeats=20)` → 100 train/test splits per model. Metrics reported: mean MAE, mean RMSE, mean R² (all with standard deviation).

### Scenarios

**`pre_event`** — predict boarding time before the event completes. Features: Station, Door_position, Cluster_behavior, People Outside, People Inside, total_people, people_ratio, Timing.

**`post_alighting`** — predict when alighting duration is already known. Adds `Alighting Time` as a feature (r = 0.91 with target).

---

## Results

### Live Station Data

| Scenario | Best Model | MAE (sec) | RMSE (sec) | R² |
|---|---|---|---|---|
| pre_event | ExtraTrees | **15.7** | 21.3 | **0.84** |
| post_alighting | ExtraTrees | **15.3** | 20.7 | **0.85** |

**Feature importance (pre_event):** `Timing` > `People Outside` > `Station` > `People Inside` > `total_people` > `people_ratio` > `Door_position` > `Cluster_behavior`

**Feature importance (post_alighting):** `Alighting Time` dominates (r = 0.91 with target), followed by `Timing` and `People Inside`.

### Survey Data

| Model | MAE (min) | R² |
|---|---|---|
| Dummy (median baseline) | 6.39 | −0.04 |
| All other models | > 6.39 | < −0.04 |

> **All survey models fail to beat the median baseline.** Self-reported boarding time is too subjective and noisy for predictive modeling with the current feature set. The saved survey model is the DummyRegressor (median predictor). This is flagged as a warning in `outputs/data_quality_report.txt`.

---

## Known Limitations

- **Small dataset**: 76 live observations across only 2 stations (Aachen Hbf, Cologne Hbf). Models may not generalise to other stations or train types without retraining.
- **Survey unpredictability**: Self-reported times are inherently noisy. No model beats the naive median baseline.
- **No confidence intervals**: The saved models produce point estimates only. Prediction intervals would require quantile regression or bootstrapping.
- **Static station list**: `Station` is the 3rd most important feature for pre-event prediction, but new stations unseen during training will fall back to the OHE `handle_unknown="ignore"` path.
