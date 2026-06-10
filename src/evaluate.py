from __future__ import annotations

import argparse
from typing import Dict

import pandas as pd
from sklearn.metrics import precision_score, recall_score, roc_auc_score


def evaluate_predictions(y_true, y_pred, y_score) -> Dict[str, float]:
    """Compute compact recruiter-friendly evaluation metrics."""
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    }


def summarize_results(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert metrics into a printable table."""
    summary = pd.DataFrame(results).T.reset_index().rename(columns={"index": "model"})
    return summary.sort_values(by="auc", ascending=False).reset_index(drop=True)


def load_results(metrics_path: str) -> pd.DataFrame:
    """Load saved metrics for quick inspection."""
    return pd.read_csv(metrics_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Display saved model evaluation metrics.")
    parser.add_argument(
        "--metrics-path",
        default="results/metrics.csv",
        help="Path to the saved metrics CSV.",
    )
    args = parser.parse_args()

    metrics = load_results(args.metrics_path)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
