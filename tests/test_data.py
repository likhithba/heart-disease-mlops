"""Tests for raw data loading, validation and cleaning."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import FEATURES, RAW_COLUMNS, TARGET
from src.data.preprocessing import (
    DataValidationError,
    clean,
    load_processed,
    load_raw,
    missing_summary,
    run,
    to_model_frame,
    validate_raw,
)


def test_load_raw_assigns_documented_columns(raw_file):
    df = load_raw(raw_file)
    assert list(df.columns) == RAW_COLUMNS
    assert len(df) == 120


def test_question_mark_becomes_nan(raw_file):
    df = load_raw(raw_file)
    assert df["ca"].isna().sum() == 1
    assert df["thal"].isna().sum() == 1
    assert all(pd.api.types.is_numeric_dtype(df[c]) for c in RAW_COLUMNS)


def test_validate_accepts_schema_conformant_data(raw_file):
    validate_raw(load_raw(raw_file))


def test_validate_rejects_out_of_domain_category(raw_df):
    bad = raw_df.copy()
    bad.loc[0, "cp"] = 9
    with pytest.raises(DataValidationError):
        validate_raw(bad)


def test_validate_rejects_wrong_columns(raw_df):
    with pytest.raises(DataValidationError):
        validate_raw(raw_df.drop(columns=["chol"]))


def test_clean_binarises_target_and_keeps_missing(raw_file):
    raw = load_raw(raw_file)
    cleaned = clean(raw)
    assert set(cleaned[TARGET].unique()) <= {0, 1}
    assert (cleaned[TARGET] == (raw["num"] > 0).astype(int)).all()
    assert "num" not in cleaned.columns
    # Missing values are preserved for in-pipeline imputation (no leakage).
    assert cleaned["ca"].isna().sum() == 1
    assert missing_summary(cleaned).index.tolist() == ["ca", "thal"]


def test_clean_drops_exact_duplicates(raw_df):
    dup = pd.concat([raw_df, raw_df.iloc[[0, 1]]], ignore_index=True)
    assert len(clean(dup)) == len(clean(raw_df))


def test_run_round_trip(tmp_path, raw_file):
    out = tmp_path / "clean.csv"
    run(raw_file, out)
    reloaded = load_processed(out)
    X, y = to_model_frame(reloaded)
    assert list(X.columns) == FEATURES
    assert X.dtypes.eq("float64").all()
    assert X.isna().sum().sum() == 2
    assert len(X) == len(y)
