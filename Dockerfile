# syntax=docker/dockerfile:1
# Production image for the heart-disease prediction API.
# Build:  docker build -t heart-disease-api:1.0.0 .
# Run:    docker run -p 8000:8000 heart-disease-api:1.0.0

# ---------- stage 1: build a virtualenv with runtime dependencies ----------
FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# ---------- stage 2: slim runtime ----------
FROM python:3.11-slim AS runtime
LABEL org.opencontainers.image.title="heart-disease-api" \
      org.opencontainers.image.description="Educational heart-disease risk classifier (BITS AIMLCZG523)" \
      org.opencontainers.image.version="1.0.0"

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/artifacts/model.joblib \
    LOG_LEVEL=INFO \
    PORT=8000

# Unprivileged user - the container never runs as root.
RUN groupadd --system --gid 10001 app && \
    useradd --system --uid 10001 --gid app --no-create-home app

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY src/ ./src/
COPY artifacts/model.joblib artifacts/model_metadata.json ./artifacts/
RUN chown -R app:app /app
USER 10001

EXPOSE 8000

# Container-level health check (no curl in slim images, so use Python).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=4).status == 200 else 1)"

# Single worker: Prometheus client metrics live in process memory. Scale with
# more containers / Kubernetes replicas instead of more workers per container.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
