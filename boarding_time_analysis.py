from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import RepeatedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


RANDOM_STATE = 42

# Columns that are numeric in the live dataset (used for preprocessor routing)
_LIVE_NUMERIC_COLS = frozenset(
    ["People Outside", "People Inside", "total_people", "people_ratio", "Alighting Time"]
)

LIVE_PRE_EVENT_FEATURES = [
    "Station",
    "Door_position",
    "Cluster_behavior",
    "People Outside",
    "People Inside",
    "total_people",
    "people_ratio",
    "Timing",
]

LIVE_POST_ALIGHTING_FEATURES = LIVE_PRE_EVENT_FEATURES + ["Alighting Time"]

SURVEY_TARGET = "Boarding_Time"
SURVEY_NUMERIC_FEATURES = ["Age"]

# Ordinal survey columns with explicit low→high category ordering
SURVEY_ORDINAL_COLS: dict[str, list[str]] = {
    "Groups":            ["Alone", "2-3 people", "4-5 people", "Large"],
    "Luggage":           ["Never", "Sometimes", "Almost always"],
    "Mobility_Status":   ["No", "Yes"],
    "Door_Impact":       ["Low", "Medium", "High"],
    "Distance_Impact":   ["Low", "Medium", "High"],
    "Crowd_Impact":      ["Low", "Medium", "High"],
    "Weather":           ["Low", "Medium", "High"],
    "Announcements":     ["Low", "Medium", "High"],
    "All-door boarding": ["Low", "Medium", "High"],
    "Stair-elevators":   ["Low", "Medium", "High"],
    "Passenger_Speed":   ["Slow", "Medium paced", "fast"],
}


@dataclass(frozen=True)
class ModelSpec:
    dataset: str
    scenario: str
    estimator_name: str
    estimator: object
    features: list[str]
    target: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate boarding-time models on the survey and live station datasets."
    )
    parser.add_argument("--live-data", default="Real time data.csv", help="Semicolon-separated live station CSV.")
    parser.add_argument("--survey-data", default="df_initial_final.csv", help="Cleaned survey CSV.")
    parser.add_argument("--output-dir", default="outputs", help="Directory for metrics and trained models.")
    parser.add_argument("--splits", type=int, default=5, help="KFold split count for cross-validation.")
    parser.add_argument("--repeats", type=int, default=20, help="RepeatedKFold repeat count.")
    return parser.parse_args()


def normalise_live_columns(columns: pd.Index) -> list[str]:
    replacements = {
        "Station ": "Station",
        "Time for getting out(in sec)": "Time for getting out (sec)",
        "Time for getting inside(in sec)": "Time for getting inside (sec)",
    }
    return [replacements.get(column.strip(), column.strip()) for column in columns]


def load_live_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    df.columns = normalise_live_columns(df.columns)
    text_columns = ["Station", "Door_position", "Cluster_behavior", "Timing"]
    numeric_columns = [
        "People Outside",
        "People Inside",
        "Time for getting out (sec)",
        "Time for getting inside (sec)",
        "Alighting Time",
        "Boarding Time",
    ]
    for column in text_columns:
        df[column] = df[column].astype(str).str.strip()
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def engineer_live_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add total_people and people_ratio from raw people counts."""
    df = df.copy()
    df["total_people"] = df["People Outside"] + df["People Inside"]
    df["people_ratio"] = df["People Outside"] / (df["People Inside"] + 1)
    return df


def load_survey_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [column.strip() for column in df.columns]
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df[SURVEY_TARGET] = pd.to_numeric(df[SURVEY_TARGET], errors="coerce")
    for column in df.columns.difference(["Age", SURVEY_TARGET]):
        df[column] = df[column].astype(str).str.strip()
    return df


def make_live_preprocessor(features: list[str]) -> ColumnTransformer:
    numeric_features = [f for f in features if f in _LIVE_NUMERIC_COLS]
    categorical_features = [f for f in features if f not in _LIVE_NUMERIC_COLS]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=1)),
                ]),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def make_survey_preprocessor(features: list[str]) -> ColumnTransformer:
    ordinal_features = [f for f in features if f in SURVEY_ORDINAL_COLS]
    ordinal_categories = [SURVEY_ORDINAL_COLS[f] for f in ordinal_features]
    numeric_features = [f for f in features if f in SURVEY_NUMERIC_FEATURES]
    nominal_features = [
        f for f in features
        if f not in SURVEY_ORDINAL_COLS and f not in SURVEY_NUMERIC_FEATURES
    ]

    transformers = []
    if numeric_features:
        transformers.append((
            "num",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_features,
        ))
    if ordinal_features:
        transformers.append((
            "ord",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ordinal", OrdinalEncoder(
                    categories=ordinal_categories,
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                )),
            ]),
            ordinal_features,
        ))
    if nominal_features:
        transformers.append((
            "cat",
            Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=1)),
            ]),
            nominal_features,
        ))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _build_pipeline(
    features: list[str], estimator: object, is_survey: bool = False
) -> TransformedTargetRegressor:
    """Wrap estimator in a full preprocessing + log-space pipeline."""
    preprocessor = make_survey_preprocessor(features) if is_survey else make_live_preprocessor(features)
    inner = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", estimator),
    ])
    return TransformedTargetRegressor(
        regressor=inner,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def candidate_specs(survey_df: pd.DataFrame) -> list[ModelSpec]:
    alphas = np.logspace(-3, 3, 13)

    # n_jobs=1 on inner estimators: cross_validate(n_jobs=-1) handles outer parallelism
    live_models = [
        ("dummy_median", DummyRegressor(strategy="median")),
        ("ridge", RidgeCV(alphas=alphas)),
        ("extra_trees", ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=1,
        )),
        ("random_forest", RandomForestRegressor(
            n_estimators=500, min_samples_leaf=3, random_state=RANDOM_STATE, n_jobs=1,
        )),
        ("hist_gradient_boosting", HistGradientBoostingRegressor(
            max_iter=300, max_leaf_nodes=15, min_samples_leaf=3, random_state=RANDOM_STATE,
        )),
    ]
    survey_models = [
        ("dummy_median", DummyRegressor(strategy="median")),
        ("ridge", RidgeCV(alphas=alphas)),
        ("extra_trees", ExtraTreesRegressor(
            n_estimators=500, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=1,
        )),
        ("random_forest", RandomForestRegressor(
            n_estimators=500, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=1,
        )),
        ("hist_gradient_boosting", HistGradientBoostingRegressor(
            max_iter=300, max_leaf_nodes=10, min_samples_leaf=4, random_state=RANDOM_STATE,
        )),
    ]

    specs: list[ModelSpec] = []
    for name, estimator in live_models:
        specs.append(ModelSpec(
            dataset="live", scenario="pre_event", estimator_name=name,
            estimator=estimator, features=LIVE_PRE_EVENT_FEATURES, target="Boarding Time",
        ))
        specs.append(ModelSpec(
            dataset="live", scenario="post_alighting", estimator_name=name,
            estimator=estimator, features=LIVE_POST_ALIGHTING_FEATURES, target="Boarding Time",
        ))

    survey_features = [col for col in survey_df.columns if col != SURVEY_TARGET]
    for name, estimator in survey_models:
        specs.append(ModelSpec(
            dataset="survey", scenario="self_reported_minutes", estimator_name=name,
            estimator=estimator, features=survey_features, target=SURVEY_TARGET,
        ))

    return specs


def evaluate_spec(df: pd.DataFrame, spec: ModelSpec, cv: RepeatedKFold) -> dict[str, float | str]:
    X = df[spec.features].copy()
    y = df[spec.target].copy()
    is_survey = spec.dataset == "survey"
    # cross_validate clones the full pipeline internally; no need to pre-clone here
    pipeline = _build_pipeline(spec.features, spec.estimator, is_survey=is_survey)

    result = cross_validate(
        pipeline, X, y,
        cv=cv,
        scoring={
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
        n_jobs=-1,
        error_score="raise",
    )

    return {
        "dataset": spec.dataset,
        "scenario": spec.scenario,
        "model": spec.estimator_name,
        "rows": len(df),
        "features": len(spec.features),
        "mae_mean": -result["test_mae"].mean(),
        "mae_std": result["test_mae"].std(),
        "rmse_mean": -result["test_rmse"].mean(),
        "rmse_std": result["test_rmse"].std(),
        "r2_mean": result["test_r2"].mean(),
        "r2_std": result["test_r2"].std(),
    }


def data_quality_report(
    live_df: pd.DataFrame, survey_df: pd.DataFrame, metrics: pd.DataFrame | None = None
) -> str:
    live_identity_check = (
        live_df["Boarding Time"] - live_df["Alighting Time"] - live_df["Time for getting inside (sec)"]
    )
    correlation_cols = [
        "Boarding Time", "Alighting Time", "Time for getting inside (sec)",
        "People Outside", "People Inside", "total_people", "people_ratio",
    ]
    live_correlations = live_df[correlation_cols].corr(numeric_only=True)

    lines = [
        "Boarding Time Estimation Data Quality Report",
        "",
        f"Live station rows: {len(live_df)}",
        f"Live stations: {', '.join(sorted(live_df['Station'].dropna().unique()))}",
        f"Live missing values: {int(live_df.isna().sum().sum())}",
        f"Live target identity max abs error: {float(live_identity_check.abs().max()):.6f}",
        "",
        "Live target correlations:",
        live_correlations.to_string(float_format=lambda v: f"{v:0.3f}"),
        "",
        f"Survey rows: {len(survey_df)}",
        f"Survey missing values: {int(survey_df.isna().sum().sum())}",
        f"Survey boarding time min/median/max minutes: "
        f"{survey_df[SURVEY_TARGET].min():0.2f} / "
        f"{survey_df[SURVEY_TARGET].median():0.2f} / "
        f"{survey_df[SURVEY_TARGET].max():0.2f}",
        "",
        "Important note:",
        "The live target is exactly Alighting Time + Time for getting inside (sec).",
        "Time for getting inside (sec) is excluded from all predictive models because it is a target component.",
    ]

    if metrics is not None:
        warnings = []
        for (dataset, scenario), group in metrics.groupby(["dataset", "scenario"]):
            dummy_rows = group[group["model"] == "dummy_median"]
            best_non_dummy = group[group["model"] != "dummy_median"].sort_values("mae_mean")
            if not dummy_rows.empty and not best_non_dummy.empty:
                dummy_mae = dummy_rows["mae_mean"].values[0]
                best_mae = best_non_dummy.iloc[0]["mae_mean"]
                best_name = best_non_dummy.iloc[0]["model"]
                if best_mae >= dummy_mae:
                    warnings.append(
                        f"  [{dataset}/{scenario}] '{best_name}' MAE={best_mae:.3f} does not beat "
                        f"median baseline MAE={dummy_mae:.3f}. Predictions are unreliable."
                    )
        if warnings:
            lines += ["", "WARNINGS — no model beats the median baseline:"] + warnings

    return "\n".join(lines)


def fit_and_save_best_models(
    live_df: pd.DataFrame,
    survey_df: pd.DataFrame,
    metrics: pd.DataFrame,
    specs: list[ModelSpec],
    output_dir: Path,
) -> None:
    for (dataset, scenario), group in metrics.groupby(["dataset", "scenario"]):
        best_row = group.sort_values(["mae_mean", "rmse_mean"], ascending=True).iloc[0]
        spec = next(
            s for s in specs
            if s.dataset == dataset and s.scenario == scenario and s.estimator_name == best_row["model"]
        )
        df = live_df if dataset == "live" else survey_df
        X = df[spec.features].copy()
        y = df[spec.target].copy()
        is_survey = dataset == "survey"

        # Clone estimator and enable all cores for the final full-data fit
        final_estimator = clone(spec.estimator)
        if hasattr(final_estimator, "n_jobs"):
            final_estimator.set_params(n_jobs=-1)

        pipeline = _build_pipeline(spec.features, final_estimator, is_survey=is_survey)
        pipeline.fit(X, y)

        model_path = output_dir / f"{dataset}_{scenario}_{spec.estimator_name}.joblib"
        joblib.dump(pipeline, model_path)

        predictions = df[spec.features].copy()
        predictions["actual"] = y.values
        predictions["predicted"] = pipeline.predict(X)
        predictions["residual"] = predictions["actual"] - predictions["predicted"]
        predictions.to_csv(output_dir / f"{dataset}_{scenario}_fitted_predictions.csv", index=False)

        save_feature_importance(pipeline, X, y, output_dir / f"{dataset}_{scenario}_feature_importance.csv")


def save_feature_importance(
    model: TransformedTargetRegressor, X: pd.DataFrame, y: pd.Series, path: Path
) -> None:
    result = permutation_importance(
        model, X, y,
        scoring="neg_mean_absolute_error",
        n_repeats=30,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    importance = pd.DataFrame({
        "feature": X.columns,
        "mae_increase_mean": result.importances_mean,
        "mae_increase_std": result.importances_std,
    }).sort_values("mae_increase_mean", ascending=False)
    importance.to_csv(path, index=False)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    live_df = load_live_data(Path(args.live_data))
    live_df = engineer_live_features(live_df)
    survey_df = load_survey_data(Path(args.survey_data))

    live_df = live_df.dropna(subset=["Boarding Time"])
    survey_df = survey_df.dropna(subset=[SURVEY_TARGET])

    cv = RepeatedKFold(n_splits=args.splits, n_repeats=args.repeats, random_state=RANDOM_STATE)
    specs = candidate_specs(survey_df)

    rows = []
    for spec in specs:
        df = live_df if spec.dataset == "live" else survey_df
        rows.append(evaluate_spec(df, spec, cv))

    metrics = pd.DataFrame(rows).sort_values(["dataset", "scenario", "mae_mean", "rmse_mean"])
    metrics.to_csv(output_dir / "model_metrics.csv", index=False)

    report = data_quality_report(live_df, survey_df, metrics=metrics)
    (output_dir / "data_quality_report.txt").write_text(report)
    fit_and_save_best_models(live_df, survey_df, metrics, specs, output_dir)

    print(report)
    print()
    print("Cross-validated model comparison:")
    print(
        metrics[["dataset", "scenario", "model", "rows", "mae_mean", "rmse_mean", "r2_mean"]].to_string(
            index=False, float_format=lambda v: f"{v:0.3f}"
        )
    )
    print()
    print(f"Artifacts written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
