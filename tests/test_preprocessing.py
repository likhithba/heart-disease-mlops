"""Tests for the shared ColumnTransformer."""

from __future__ import annotations

import numpy as np

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES
from src.features.build_features import build_preprocessor


def test_output_has_no_missing_values(xy):
    X, _ = xy
    X = X.copy()
    X.loc[0, "ca"] = np.nan
    X.loc[1, "thal"] = np.nan
    out = build_preprocessor().fit_transform(X)
    assert not np.isnan(out).any()


def test_numeric_features_are_standardised(xy):
    X, _ = xy
    pre = build_preprocessor().fit(X)
    out = pre.transform(X)[:, : len(NUMERIC_FEATURES)]
    assert np.allclose(out.mean(axis=0), 0, atol=1e-7)
    assert np.allclose(out.std(axis=0), 1, atol=1e-7)


def test_categorical_features_are_one_hot_encoded(xy):
    X, _ = xy
    names = build_preprocessor().fit(X).get_feature_names_out()
    assert "cat__cp_4.0" in names
    assert "cat__thal_7.0" in names
    # Binary columns are encoded as a single indicator (drop="if_binary").
    assert sum(n.startswith("cat__sex_") for n in names) == 1
    assert all(any(n.startswith(f"cat__{c}_") for n in names) for c in CATEGORICAL_FEATURES)


def test_imputer_statistics_come_from_training_data_only(xy):
    """Fitting on train must not see test values (leakage guard)."""
    X, _ = xy
    train, test = X.iloc[:80].copy(), X.iloc[80:].copy()
    test["chol"] = 10_000.0  # extreme values only in test
    pre = build_preprocessor().fit(train)
    learned_median = pre.named_transformers_["num"].named_steps["imputer"].statistics_
    assert learned_median[NUMERIC_FEATURES.index("chol")] == train["chol"].median()


def test_unseen_category_does_not_crash(xy):
    X, _ = xy
    pre = build_preprocessor().fit(X)
    row = X.iloc[[0]].copy()
    row["cp"] = 99.0
    assert pre.transform(row).shape[1] == len(pre.get_feature_names_out())
