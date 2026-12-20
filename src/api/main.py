"""FastAPI prediction service for the heart-disease classifier.

Endpoints
---------
GET  /          service info and links
GET  /health    liveness: process is up (always 200 while the app runs)
GET  /ready     readiness: 200 only when the model is loaded, else 503
GET  /metrics   Prometheus metrics (text exposition format)
POST /predict   validated patient features -> prediction + probability

Configuration (environment variables): ``MODEL_PATH``, ``LOG_LEVEL``.

Run locally::

    uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api import metrics as m
from src.api.schemas import HealthResponse, PatientFeatures, PredictionResponse
from src.config import MODEL_METADATA_PATH, MODEL_PATH
from src.models.predict import ModelNotLoadedError, load_metadata, load_model
from src.models.predict import predict as run_prediction

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()


class JsonFormatter(logging.Formatter):
    """One JSON object per line - easy to ship to any log aggregator."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update(getattr(record, "extra_fields", {}))
        return json.dumps(payload)


def configure_logging() -> logging.Logger:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    log = logging.getLogger("heart_api")
    log.handlers = [handler]
    log.setLevel(LOG_LEVEL)
    log.propagate = False
    return log


logger = configure_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup; the service stays up (not ready) if it fails."""
    model_path = Path(os.getenv("MODEL_PATH", str(MODEL_PATH)))
    app.state.model = None
    app.state.metadata = {}
    try:
        app.state.model = load_model(model_path)
        app.state.metadata = load_metadata(model_path.parent / MODEL_METADATA_PATH.name)
        m.MODEL_LOADED.set(1)
        m.MODEL_INFO.info(
            {
                "name": str(app.state.metadata.get("model_name", "unknown")),
                "version": str(app.state.metadata.get("model_version", "unknown")),
            }
        )
        logger.info("model loaded", extra={"extra_fields": {"model_path": str(model_path)}})
    except ModelNotLoadedError as exc:
        m.MODEL_LOADED.set(0)
        logger.error("model not loaded", extra={"extra_fields": {"error": str(exc)}})
    yield


app = FastAPI(
    title="Heart Disease Risk Prediction API",
    description=(
        "Educational MLOps project (BITS Pilani AIMLCZG523). Predicts presence of heart "
        "disease (UCI Cleveland `num > 0`) from 13 clinical attributes. "
        "**Not a medical device or diagnosis.**"
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _route_template(request: Request) -> str:
    """Route path template (low-cardinality label) or 'unmatched'."""
    route = request.scope.get("route")
    return getattr(route, "path", "unmatched")


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    """Log and measure every request. Request bodies are never logged."""
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    start = time.perf_counter()
    status_code = 500
    m.REQUESTS_IN_PROGRESS.inc()
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    finally:
        duration = time.perf_counter() - start
        endpoint = _route_template(request)
        m.REQUESTS_IN_PROGRESS.dec()
        m.REQUESTS_TOTAL.labels(request.method, endpoint, str(status_code)).inc()
        m.REQUEST_LATENCY.labels(request.method, endpoint).observe(duration)
        if endpoint == "/predict":
            m.PREDICTIONS_TOTAL.labels("success" if status_code == 200 else "failure").inc()
        if endpoint != "/metrics":  # avoid flooding logs with scrape requests
            logger.info(
                "request",
                extra={
                    "extra_fields": {
                        "request_id": request_id,
                        "method": request.method,
                        "endpoint": endpoint,
                        "status_code": status_code,
                        "duration_ms": round(duration * 1000, 2),
                        "prediction_success": (status_code == 200)
                        if endpoint == "/predict"
                        else None,
                    }
                },
            )


@app.exception_handler(Exception)
async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    """Never leak stack traces to clients; log the type server-side."""
    logger.error(
        "unhandled error",
        extra={"extra_fields": {"endpoint": request.url.path, "error_type": type(exc).__name__}},
    )
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": app.title, "docs": "/docs", "health": "/health", "metrics": "/metrics"}


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(request: Request) -> HealthResponse:
    """Liveness probe: the process is running. Reports model status for humans."""
    loaded = request.app.state.model is not None
    meta = request.app.state.metadata
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        model_name=meta.get("model_name"),
        model_version=meta.get("model_version"),
    )


@app.get("/ready", tags=["ops"])
def ready(request: Request) -> JSONResponse:
    """Readiness probe: only route traffic here once the model is loaded."""
    if request.app.state.model is None:
        return JSONResponse(status_code=503, content={"ready": False})
    return JSONResponse(status_code=200, content={"ready": True})


@app.get("/metrics", tags=["ops"])
def metrics() -> Response:
    """Prometheus scrape endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictionResponse, tags=["model"])
def predict(features: PatientFeatures, request: Request) -> PredictionResponse:
    """Predict heart-disease presence for one patient record."""
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    result = run_prediction(features.model_dump(), model=model)[0]
    m.PREDICTED_CLASS_TOTAL.labels(str(result["prediction"])).inc()
    m.PREDICTION_PROBABILITY.observe(result["probability"])
    meta = request.app.state.metadata
    return PredictionResponse(
        **result,
        model_name=str(meta.get("model_name", "unknown")),
        model_version=str(meta.get("model_version", "unknown")),
    )
