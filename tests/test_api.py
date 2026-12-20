"""API tests with FastAPI's TestClient (HTTPX under the hood)."""

from __future__ import annotations

import pytest


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_ready_ok(client):
    assert client.get("/ready").status_code == 200


def test_predict_valid_request(client, valid_payload):
    r = client.post("/predict", json=valid_payload)
    assert r.status_code == 200
    body = r.json()
    assert body["prediction"] in (0, 1)
    assert 0 <= body["probability"] <= 1
    assert body["prediction_label"] in ("No heart disease", "Heart disease")
    assert body["model_name"] == "test_logreg"
    assert "x-request-id" in r.headers


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("age", -5),
        ("cp", 7),
        ("thal", 4),
        ("chol", 5000),
        ("sex", "male"),
        ("oldpeak", -1),
    ],
)
def test_predict_rejects_invalid_values(client, valid_payload, field, value):
    payload = dict(valid_payload, **{field: value})
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert field in str(r.json()["detail"])


def test_predict_rejects_missing_field(client, valid_payload):
    valid_payload.pop("thalach")
    assert client.post("/predict", json=valid_payload).status_code == 422


def test_predict_rejects_unknown_field(client, valid_payload):
    valid_payload["cholesterol"] = 200
    assert client.post("/predict", json=valid_payload).status_code == 422


def test_predict_rejects_non_json(client):
    r = client.post("/predict", content="not json", headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_metrics_endpoint_counts_requests(client, valid_payload):
    client.post("/predict", json=valid_payload)
    client.post("/predict", json={})
    text = client.get("/metrics").text
    assert "api_requests_total" in text
    assert 'endpoint="/predict"' in text
    assert 'model_predictions_total{outcome="success"}' in text
    assert 'model_predictions_total{outcome="failure"}' in text
    assert "api_request_duration_seconds_bucket" in text


def test_service_without_model_is_live_but_not_ready(client_without_model, valid_payload):
    assert client_without_model.get("/health").json()["status"] == "degraded"
    assert client_without_model.get("/ready").status_code == 503
    r = client_without_model.post("/predict", json=valid_payload)
    assert r.status_code == 503
    assert "Traceback" not in r.text
