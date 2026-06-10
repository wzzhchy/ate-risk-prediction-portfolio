from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.evaluate import evaluate_predictions, summarize_results
from src.feature_engineering import prepare_model_inputs
from src.preprocessing import (
    create_synthetic_dataset,
    load_dataset,
    split_patients,
)


def train_models(data_path: Path, results_dir: Path, random_state: int = 42) -> None:
    if not data_path.exists():
        create_synthetic_dataset(data_path, random_state=random_state)

    dataframe = load_dataset(data_path)
    train_df, test_df = split_patients(dataframe, random_state=random_state)

    X_train, y_train = prepare_model_inputs(train_df)
    X_test, y_test = prepare_model_inputs(test_df)

    sampler = RandomUnderSampler(random_state=random_state)
    X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,
            min_samples_leaf=2,
            random_state=random_state,
        ),
        "xgboost": XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
        ),
    }

    results = {}
    prediction_rows = []
    for model_name, model in models.items():
        model.fit(X_resampled, y_resampled)
        y_pred = model.predict(X_test)
        y_score = model.predict_proba(X_test)[:, 1]
        results[model_name] = evaluate_predictions(y_test, y_pred, y_score)

        prediction_frame = test_df[["patient_id", "label"]].copy()
        prediction_frame["model"] = model_name
        prediction_frame["predicted_label"] = y_pred
        prediction_frame["predicted_score"] = y_score
        prediction_rows.append(prediction_frame)

    results_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_results(results)
    summary.to_csv(results_dir / "metrics.csv", index=False)
    Path(results_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    all_predictions = pd.concat(prediction_rows, ignore_index=True)
    all_predictions.to_csv(results_dir / "predictions.csv", index=False)

    print(summary.to_string(index=False))
    print(f"\nSaved metrics to {results_dir / 'metrics.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ATE risk prediction models.")
    parser.add_argument(
        "--data-path",
        default="data/synthetic_ehr.csv",
        help="Path to the synthetic dataset CSV.",
    )
    parser.add_argument(
        "--results-dir",
        default="results",
        help="Directory where metrics and predictions will be written.",
    )
    parser.add_argument(
        "--random-state",
        default=42,
        type=int,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    train_models(
        data_path=Path(args.data_path),
        results_dir=Path(args.results_dir),
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
