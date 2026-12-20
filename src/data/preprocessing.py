"""Load, validate and clean the raw Cleveland heart-disease file.

Design decision - what happens here vs. in the model pipeline:

* Here we only do *deterministic, row-independent* cleaning that does not learn
  anything from the data: attach the documented column names, turn the ``?``
  missing-value token into ``NaN``, enforce numeric types, check documented
  value domains, binarise the target and drop exact duplicate rows.
* Missing values are deliberately **not** imputed here. Imputation learns a
  statistic (median / most frequent value) and must therefore be fitted on the
  training split only, inside the scikit-learn pipeline, to avoid train/test
  leakage. See ``src/features/build_features.py``.

Usage::

    python -m src.data.preprocessing
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURES,
    MISSING_TOKEN,
    NUMERIC_FEATURES,
    PROCESSED_FILE,
    RAW_CLEVELAND_FILE,
    RAW_COLUMNS,
    RAW_TARGET,
    TARGET,
)

logger = logging.getLogger(__name__)

# Documented value domains from heart-disease.names. Used for validation only.
ALLOWED_CATEGORIES: dict[str, set[int]] = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "thal": {3, 6, 7},
}
NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "age": (1, 120),
    "trestbps": (50, 250),
    "chol": (50, 700),
    "thalach": (50, 250),
    "oldpeak": (0, 10),
    "ca": (0, 3),
}


class DataValidationError(ValueError):
    """Raised when the raw data does not match the documented schema."""


def load_raw(path: Path = RAW_CLEVELAND_FILE) -> pd.DataFrame:
    """Read the headerless, comma-separated raw file with ``?`` as missing."""
    df = pd.read_csv(path, header=None, names=RAW_COLUMNS, na_values=[MISSING_TOKEN])
    # Every column is numeric in the documented schema.
    for col in RAW_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")
    logger.info("Loaded raw data %s with shape %s", path, df.shape)
    return df


def validate_raw(df: pd.DataFrame) -> None:
    """Check column set, target domain and documented feature domains."""
    if list(df.columns) != RAW_COLUMNS:
        raise DataValidationError(f"Unexpected columns: {list(df.columns)}")
    if df.empty:
        raise DataValidationError("Raw dataframe is empty")
    bad_target = set(df[RAW_TARGET].dropna().unique()) - {0, 1, 2, 3, 4}
    if bad_target or df[RAW_TARGET].isna().any():
        raise DataValidationError(f"Target 'num' outside 0-4 or missing: {bad_target}")
    for col, allowed in ALLOWED_CATEGORIES.items():
        observed = set(df[col].dropna().astype(int).unique())
        if not observed <= allowed:
            raise DataValidationError(f"{col} has unexpected values {observed - allowed}")
    for col, (lo, hi) in NUMERIC_RANGES.items():
        series = df[col].dropna()
        if ((series < lo) | (series > hi)).any():
            raise DataValidationError(f"{col} outside plausible range [{lo}, {hi}]")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Return the cleaned modelling table (features + binary target).

    ``num`` (0-4) is collapsed to ``target`` = 1 when ``num > 0``. This follows
    the dataset documentation, where 0 means <50% vessel narrowing and 1-4 mean
    >50% narrowing; experiments in the literature focus on presence vs absence.
    """
    out = df.copy()
    out[TARGET] = (out[RAW_TARGET] > 0).astype(int)
    out = out.drop(columns=[RAW_TARGET])
    n_before = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    if len(out) != n_before:
        logger.info("Dropped %d exact duplicate rows", n_before - len(out))
    # Categorical codes are stored as floats in the raw file (e.g. "3.0");
    # use the nullable integer type so missing values survive as <NA>.
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype("Int64")
    out["ca"] = out["ca"].astype("float64")
    return out[FEATURES + [TARGET]]


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Count and percentage of missing values per column (non-zero only)."""
    counts = df.isna().sum()
    summary = pd.DataFrame({"missing": counts, "percent": (counts / len(df) * 100).round(2)})
    return summary[summary["missing"] > 0]


def to_model_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split the cleaned table into ``X`` (float features) and ``y``.

    Nullable integer columns are converted to float with ``NaN`` so that the
    scikit-learn imputers receive a plain numeric array.
    """
    X = df[FEATURES].astype("float64").replace({pd.NA: np.nan})
    y = df[TARGET].astype(int)
    return X, y


def run(raw_path: Path = RAW_CLEVELAND_FILE, out_path: Path = PROCESSED_FILE) -> pd.DataFrame:
    """Load, validate, clean and persist the processed dataset."""
    raw = load_raw(raw_path)
    validate_raw(raw)
    cleaned = clean(raw)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(out_path, index=False)
    logger.info(
        "Wrote %s: %d rows, %d features, positives=%d, missing=%s",
        out_path,
        len(cleaned),
        len(FEATURES),
        int(cleaned[TARGET].sum()),
        missing_summary(cleaned)["missing"].to_dict(),
    )
    return cleaned


def load_processed(path: Path = PROCESSED_FILE) -> pd.DataFrame:
    """Read the processed CSV written by :func:`run`."""
    df = pd.read_csv(path)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("Int64")
    for col in NUMERIC_FEATURES:
        df[col] = df[col].astype("float64")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()
