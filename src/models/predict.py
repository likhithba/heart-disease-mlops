"""Inference module: load the packaged pipeline and score new records.

The saved artifact is the *whole* scikit-learn ``Pipeline`` (fitted
ColumnTransformer + classifier), so callers pass raw feature values and the
identical training-time preprocessing is applied automatically.

Usage::

    python -m src.models.predict --json '{"age": 63, "sex": 1, ...}'
"""

from __future__ import annotations

import argparse
import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import FEATURES, MODEL_METADATA_PATH, MODEL_PATH, TARGET_LABELS

logger = logging.getLogger(__name__)


class ModelNotLoadedError(RuntimeError):
    """Raised when the model artifact cannot be found or loaded."""


def load_model(path: Path = MODEL_PATH):
    """Load the joblib pipeline from ``path``."""
    path = Path(path)
    if not path.exists():
        raise ModelNotLoadedError(f"Model artifact not found at {path}")
    model = joblib.load(path)
    if not hasattr(model, "predict_proba"):
        raise ModelNotLoadedError("Loaded object does not implement predict_proba")
    logger.info("Loaded model from %s", path)
    return model


def load_metadata(path: Path = MODEL_METADATA_PATH) -> dict[str, Any]:
    """Return model metadata, or an empty dict if the file is absent."""
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


@lru_cache(maxsize=1)
def get_model():
    """Process-wide cached model instance."""
    return load_model()


def to_frame(records: dict | list[dict]) -> pd.DataFrame:
    """Convert one record or a list of records to a frame in training column order."""
    if isinstance(records, dict):
        records = [records]
    df = pd.DataFrame.from_records(records)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required features: {missing}")
    # Extra keys are ignored; order and dtype match the training frame.
    return df[FEATURES].astype("float64")


def predict(records: dict | list[dict], model=None, threshold: float = 0.5) -> list[dict]:
    """Return prediction, label and probability for each record."""
    model = model if model is not None else get_model()
    X = to_frame(records)
    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= threshold).astype(int)
    return [
        {
            "prediction": int(p),
            "prediction_label": TARGET_LABELS[int(p)],
            "probability": round(float(pr), 4),
            "confidence": round(float(max(pr, 1 - pr)), 4),
        }
        for p, pr in zip(preds, proba, strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Score one patient record")
    parser.add_argument("--json", required=True, help="JSON object with the 13 features")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    result = predict(json.loads(args.json))[0]
    logger.info("Result: %s", result)
    print(json.dumps(result, indent=2))  # CLI output for the user


if __name__ == "__main__":
    main()
