"""Tests for training helpers, packaging, loading and inference."""

from __future__ import annotations

import joblib
import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.features.build_features import build_pipeline
from src.models.evaluate import compute_metrics, evaluate_model
from src.models.predict import ModelNotLoadedError, load_model, predict, to_frame
from src.models.train import refit_auc_then_recall, select_best


def test_random_forest_pipeline_trains_and_beats_chance(xy):
    X, y = xy
    model = build_pipeline(RandomForestClassifier(n_estimators=50, random_state=0)).fit(X, y)
    metrics, _, proba = evaluate_model(model, X, y)
    assert metrics["roc_auc"] > 0.7
    assert ((proba >= 0) & (proba <= 1)).all()


def test_training_is_deterministic(xy):
    X, y = xy
    p1 = build_pipeline(RandomForestClassifier(n_estimators=30, random_state=1)).fit(X, y)
    p2 = build_pipeline(RandomForestClassifier(n_estimators=30, random_state=1)).fit(X, y)
    assert np.array_equal(p1.predict_proba(X), p2.predict_proba(X))


def test_compute_metrics_values():
    m = compute_metrics([0, 0, 1, 1], [0, 1, 1, 0], [0.1, 0.6, 0.9, 0.4])
    assert m["accuracy"] == 0.5
    assert m["recall"] == 0.5
    assert m["false_negatives"] == 1
    assert m["roc_auc"] == 0.75


def test_select_best_prefers_recall_within_auc_tolerance():
    a = {"model": "a", "cv": {"roc_auc_mean": 0.910, "recall_mean": 0.70}}
    b = {"model": "b", "cv": {"roc_auc_mean": 0.905, "recall_mean": 0.85}}
    c = {"model": "c", "cv": {"roc_auc_mean": 0.850, "recall_mean": 0.99}}
    assert select_best([a, b, c])["model"] == "b"


def test_saved_model_round_trip(model_dir, xy):
    X, _ = xy
    model = load_model(model_dir / "model.joblib")
    original = joblib.load(model_dir / "model.joblib")
    assert np.allclose(model.predict_proba(X), original.predict_proba(X))


def test_load_model_missing_file_raises(tmp_path):
    with pytest.raises(ModelNotLoadedError):
        load_model(tmp_path / "nope.joblib")


def test_predict_output_structure(trained_pipeline, valid_payload):
    result = predict(valid_payload, model=trained_pipeline)[0]
    assert set(result) == {"prediction", "prediction_label", "probability", "confidence"}
    assert result["prediction"] in (0, 1)
    assert 0.0 <= result["probability"] <= 1.0
    assert result["confidence"] >= 0.5


def test_predict_batch_and_missing_feature(trained_pipeline, valid_payload):
    assert len(predict([valid_payload, valid_payload], model=trained_pipeline)) == 2
    bad = dict(valid_payload)
    bad.pop("chol")
    with pytest.raises(ValueError, match="chol"):
        to_frame(bad)


def test_refit_rule_breaks_auc_ties_with_recall():
    cv = {
        "mean_test_roc_auc": [0.9079, 0.9078, 0.8800],
        "mean_test_recall": [0.77, 0.83, 0.95],
    }
    assert refit_auc_then_recall(cv) == 1
