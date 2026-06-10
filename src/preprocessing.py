from __future__ import annotations

from pathlib import Path
from typing import Tuple

import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


SELECTED_DIAGNOSIS_CODES = [
    "4019",   # Hypertension
    "41090",  # Myocardial infarction history
    "41400",  # Coronary artery disease
    "42731",  # Atrial fibrillation
    "4280",   # Heart failure
    "44021",  # Peripheral vascular disease
    "4439",   # Peripheral circulatory disease
    "25000",  # Type 2 diabetes
    "2724",   # Hyperlipidemia
    "43491",  # Cerebral artery occlusion
    "5859",   # Chronic kidney disease
    "V5867",  # Long-term insulin use
]


def create_synthetic_dataset(
    output_path: str | Path,
    n_patients: int = 240,
    random_state: int = 42,
) -> pd.DataFrame:
    """Create a public-safe synthetic dataset with ATE-like risk structure."""
    rng = np.random.default_rng(random_state)
    output_path = Path(output_path)

    patient_ids = [f"P{index:04d}" for index in range(1, n_patients + 1)]
    genders = rng.choice(["F", "M"], size=n_patients, p=[0.48, 0.52])
    ages = rng.integers(50, 91, size=n_patients)

    code_weights = np.array([0.18, 0.08, 0.12, 0.08, 0.08, 0.08, 0.07, 0.11, 0.1, 0.04, 0.04, 0.02])
    code_weights = code_weights / code_weights.sum()

    diagnosis_lists = []
    labels = []
    for age, gender in zip(ages, genders):
        n_codes = int(rng.integers(2, 6))
        codes = list(rng.choice(SELECTED_DIAGNOSIS_CODES, size=n_codes, replace=False, p=code_weights))

        if age >= 72 and rng.random() < 0.55 and "4019" not in codes:
            codes.append("4019")
        if age >= 75 and rng.random() < 0.4 and "41400" not in codes:
            codes.append("41400")
        if rng.random() < 0.22 and "25000" not in codes:
            codes.append("25000")

        risk_score = -4.2
        risk_score += max(age - 50, 0) * 0.06
        risk_score += 1.35 * ("44021" in codes)
        risk_score += 1.15 * ("42731" in codes)
        risk_score += 0.95 * ("41400" in codes)
        risk_score += 0.85 * ("4280" in codes)
        risk_score += 0.55 * ("25000" in codes)
        risk_score += 0.35 * (gender == "M")
        risk_score += float(rng.normal(0.0, 0.45))

        probability = 1 / (1 + np.exp(-risk_score))
        label = int(rng.random() < probability)

        if label == 1 and "44021" not in codes and rng.random() < 0.5:
            codes.append("44021")

        diagnosis_lists.append(";".join(sorted(codes)))
        labels.append(label)

    synthetic_df = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "age": ages,
            "gender": genders,
            "diagnosis_codes": diagnosis_lists,
            "label": labels,
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    synthetic_df.to_csv(output_path, index=False)
    return synthetic_df


def load_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the portfolio dataset from disk."""
    return pd.read_csv(csv_path)


def split_patients(
    dataframe: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a patient-level split."""
    train_ids, test_ids = train_test_split(
        dataframe["patient_id"],
        test_size=test_size,
        stratify=dataframe["label"],
        random_state=random_state,
    )

    train_df = dataframe[dataframe["patient_id"].isin(train_ids)].reset_index(drop=True)
    test_df = dataframe[dataframe["patient_id"].isin(test_ids)].reset_index(drop=True)
    return train_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic public-safe EHR dataset.")
    parser.add_argument(
        "--output-path",
        default="data/synthetic_ehr.csv",
        help="Where the synthetic CSV will be saved.",
    )
    parser.add_argument(
        "--n-patients",
        default=240,
        type=int,
        help="Number of synthetic patients to generate.",
    )
    parser.add_argument(
        "--random-state",
        default=42,
        type=int,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    dataframe = create_synthetic_dataset(
        output_path=args.output_path,
        n_patients=args.n_patients,
        random_state=args.random_state,
    )
    print(dataframe.head().to_string(index=False))
    print(f"\nSaved synthetic dataset to {args.output_path}")


if __name__ == "__main__":
    main()
