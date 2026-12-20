"""Prometheus metric definitions for the API (module-level singletons).

Label values are kept low-cardinality: ``endpoint`` is the route template
(e.g. ``/predict``), never the raw URL, and no patient data is used as a label.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram, Info

REQUESTS_TOTAL = Counter(
    "api_requests_total",
    "Total HTTP requests handled by the API",
    ["method", "endpoint", "status_code"],
)
REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
REQUESTS_IN_PROGRESS = Gauge("api_requests_in_progress", "Requests currently being processed")
PREDICTIONS_TOTAL = Counter(
    "model_predictions_total",
    "Prediction requests by outcome (success / failure)",
    ["outcome"],
)
PREDICTED_CLASS_TOTAL = Counter(
    "model_predicted_class_total",
    "Number of predictions per predicted class",
    ["predicted_class"],
)
PREDICTION_PROBABILITY = Histogram(
    "model_prediction_probability",
    "Distribution of predicted probability of heart disease (model-level drift signal)",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
MODEL_LOADED = Gauge("model_loaded", "1 if the model artifact is loaded, else 0")
MODEL_INFO = Info("model", "Metadata of the served model")
