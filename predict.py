"""Load a trained model pipeline and predict boarding time for a new observation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


def _add_engineered_features(features: dict) -> dict:
    """Auto-compute total_people and people_ratio when raw counts are present."""
    if "People Outside" in features and "People Inside" in features:
        outside = float(features["People Outside"])
        inside = float(features["People Inside"])
        features = dict(features)
        features.setdefault("total_people", outside + inside)
        features.setdefault("people_ratio", outside / (inside + 1))
    return features


def predict(model_path: str | Path, features: dict) -> float:
    model = joblib.load(model_path)
    features = _add_engineered_features(features)
    X = pd.DataFrame([features])
    return float(model.predict(X)[0])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict boarding time using a saved model pipeline."
    )
    parser.add_argument("model", help="Path to .joblib model file (from outputs/).")
    parser.add_argument(
        "--features",
        required=True,
        metavar="JSON",
        help=(
            'Feature values as a JSON object. For live models, supply "People Outside" and '
            '"People Inside" and total_people/people_ratio are computed automatically. '
            'Example (pre-event): \'{"Station": "Aachen Hbf", "Door_position": "Front", '
            '"Cluster_behavior": "Queue", "People Outside": 15, "People Inside": 10, '
            '"Timing": "Peak hours & Working days"}\''
        ),
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")

    features = json.loads(args.features)
    pred = predict(model_path, features)
    units = "minutes" if "survey" in model_path.name else "seconds"
    print(f"Predicted boarding time: {pred:.1f} {units}")


if __name__ == "__main__":
    main()
