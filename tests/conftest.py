"""Shared pytest fixtures.

Tests use small *synthetic* data that respects the documented UCI schema, so
the suite is fast, deterministic and needs no network or real dataset.
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from src.config import FEATURES, RAW_COLUMNS, TARGET
from src.features.build_features import build_pipeline


def make_synthetic_raw(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """Raw-format frame (14 columns incl. ``num`` 0-4) with a learnable signal."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "age": rng.integers(29, 78, n),
            "sex": rng.integers(0, 2, n),
            "cp": rng.integers(1, 5, n),
            "trestbps": rng.integers(94, 200, n),
            "chol": rng.integers(126, 564, n),
            "fbs": rng.integers(0, 2, n),
            "restecg": rng.integers(0, 3, n),
            "thalach": rng.integers(71, 202, n),
            "exang": rng.integers(0, 2, n),
            "oldpeak": rng.uniform(0, 6.2, n).round(1),
            "slope": rng.integers(1, 4, n),
            "ca": rng.integers(0, 4, n).astype(float),
            "thal": rng.choice([3, 6, 7], n).astype(float),
        }
    )
    risk = (df["cp"] == 4).astype(int) + df["exang"] + (df["oldpeak"] > 1.5).astype(int)
    df["num"] = np.where(risk >= 2, rng.integers(1, 5, n), 0)
    return df[RAW_COLUMNS]


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_synthetic_raw()


@pytest.fixture
def raw_file(tmp_path, raw_df):
    """Write synthetic data in the exact UCI raw format, with '?' for missing."""
    lines = []
    for i, row in enumerate(raw_df.itertuples(index=False)):
        values = [str(v) for v in row]
        if i == 3:
            values[RAW_COLUMNS.index("ca")] = "?"
        if i == 7:
            values[RAW_COLUMNS.index("thal")] = "?"
        lines.append(",".join(values))
    path = tmp_path / "processed.cleveland.data"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def xy(raw_df):
    X = raw_df[FEATURES].astype(float)
    y = (raw_df["num"] > 0).astype(int).rename(TARGET)
    return X, y


@pytest.fixture
def trained_pipeline(xy):
    X, y = xy
    return build_pipeline(LogisticRegression(max_iter=500)).fit(X, y)


@pytest.fixture
def model_dir(tmp_path, trained_pipeline):
    """A directory holding model.joblib + model_metadata.json like artifacts/."""
    d = tmp_path / "artifacts"
    d.mkdir()
    joblib.dump(trained_pipeline, d / "model.joblib")
    (d / "model_metadata.json").write_text(
        json.dumps({"model_name": "test_logreg", "model_version": "test"})
    )
    return d


@pytest.fixture
def client(model_dir, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_dir / "model.joblib"))
    from src.api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.joblib"))
    from src.api.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def valid_payload() -> dict:
    from src.api.schemas import EXAMPLE_PATIENT

    return dict(EXAMPLE_PATIENT)
