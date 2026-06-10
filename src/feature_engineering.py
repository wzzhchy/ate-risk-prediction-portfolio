from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import pandas as pd

from src.preprocessing import SELECTED_DIAGNOSIS_CODES


def parse_diagnosis_codes(code_string: str) -> List[str]:
    """Convert a semicolon-delimited diagnosis string into a code list."""
    if pd.isna(code_string) or not str(code_string).strip():
        return []
    return [code.strip() for code in str(code_string).split(";") if code.strip()]


def binary_encode_diagnosis_codes(
    dataframe: pd.DataFrame,
    selected_codes: Sequence[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Create age, gender, and diagnosis code indicator features."""
    selected_codes = list(selected_codes or SELECTED_DIAGNOSIS_CODES)
    encoded = dataframe[["patient_id", "age", "gender", "label"]].copy()
    encoded["gender_male"] = (encoded["gender"] == "M").astype(int)
    encoded = encoded.drop(columns=["gender"])

    parsed_codes = dataframe["diagnosis_codes"].apply(parse_diagnosis_codes)
    for code in selected_codes:
        encoded[f"dx_{code}"] = parsed_codes.apply(lambda codes: int(code in codes))

    y = encoded.pop("label")
    return encoded, y


def prepare_model_inputs(
    dataframe: pd.DataFrame,
    selected_codes: Iterable[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Return a modeling matrix indexed by patient_id."""
    features, labels = binary_encode_diagnosis_codes(dataframe, selected_codes=selected_codes)
    features = features.set_index("patient_id")
    labels.index = features.index
    return features, labels
