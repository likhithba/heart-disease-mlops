# Heart Disease Risk Classification – End-to-End MLOps

**BITS Pilani WILP · AIMLCZG523 Machine Learning Operations · Assignment 01**

An end-to-end, reproducible MLOps project: data acquisition, EDA, feature engineering, model training and tuning, MLflow experiment tracking, model packaging, a FastAPI prediction service, automated tests, GitHub Actions CI, Docker, Kubernetes, and Prometheus/Grafana monitoring. It predicts the presence of heart disease from 13 clinical attributes in the UCI Heart Disease (Cleveland) dataset.

> **Educational project only.** The model was trained on 303 patient records from a 1988 research dataset. It is not clinically validated and its output is **not a medical diagnosis**.

GitHub repository: https://github.com/likhithba/name-it-heart-disease-mlops

---

## Contents
1. [Results summary](#results-summary)
2. [Architecture](#architecture)
3. [Repository structure](#repository-structure)
4. [Quick start (local Python)](#quick-start-local-python)
5. [Dataset](#dataset)
6. [Training and MLflow](#training-and-mlflow)
7. [API](#api)
8. [Testing and linting](#testing-and-linting)
9. [CI/CD pipeline](#cicd-pipeline)
10. [Docker](#docker)
11. [Kubernetes](#kubernetes)
12. [Monitoring](#monitoring)
13. [Reproducibility](#reproducibility)
14. [Limitations](#limitations)
15. [Further documentation](#further-documentation)

---

## Results summary

Stratified 80/20 split (242 train / 61 test, seed 42). Model selection used **5-fold cross-validation on the training split only**. The rule: highest mean CV ROC-AUC, with models within 0.01 AUC treated as tied and the tie broken by higher CV recall. The test split was used only for the final report.

| Model (tuned) | CV ROC-AUC | CV Recall | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test FN / FP |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** ✅ selected | **0.908** | **0.828** | 0.885 | 0.818 | **0.964** | 0.885 | **0.959** | **1** / 6 |
| Random Forest | 0.902 | 0.774 | 0.885 | 0.839 | 0.929 | 0.881 | 0.949 | 2 / 5 |
| XGBoost | 0.896 | 0.783 | 0.885 | 0.862 | 0.893 | 0.877 | 0.951 | 3 / 4 |

Selected hyper-parameters: `C=1.0`, L2 penalty, `class_weight="balanced"`. Numbers are from the committed run (Windows, Python 3.11.9). A Linux run gave identical results except tuned XGBoost CV AUC 0.8946 vs 0.8960 (same parameters, same test scores), a normal cross-platform floating-point difference. Baselines and the full table are in [`reports/model_comparison.csv`](reports/model_comparison.csv). The run logged 83 MLflow runs: 3 baseline, 3 tuning parents with 76 nested candidates, and 1 final run.

**Why recall matters here.** A false negative (a patient with disease predicted as healthy) is the costliest error in a screening context, because it can delay follow-up. That's why recall breaks near-ties, and why `class_weight="balanced"` was chosen: it lifted CV recall from 0.774 to 0.828 with no loss of AUC. The flip side is more false positives (6 of 33 healthy test patients were flagged). With only 61 test patients, one misclassification moves recall by about 3.6 points, so cross-validated numbers are the more reliable estimate.

---

## Architecture

![Architecture](reports/diagrams/architecture.png)

Mermaid sources: [`reports/diagrams/architecture.mmd`](reports/diagrams/architecture.mmd), [`reports/diagrams/inference_flow.mmd`](reports/diagrams/inference_flow.mmd).

```mermaid
flowchart LR
    A[Client] -->|POST /predict JSON| B[FastAPI + middleware]
    B --> C{Pydantic validation}
    C -->|invalid| X[HTTP 422]
    C -->|valid| D[Fitted ColumnTransformer]
    D --> E[Logistic Regression]
    E --> F[Prediction + probability]
    F --> G[JSON response]
    B -.->|metrics| M[(Prometheus /metrics)]
```

---

## Repository structure

```
heart-disease-mlops/
├── data/
│   ├── raw/                  # official UCI files, byte-for-byte + download_manifest.json (sha256)
│   ├── processed/            # heart_cleveland_clean.csv (generated)
│   └── README.md
├── notebooks/01_exploratory_data_analysis.ipynb   # executed EDA notebook
├── src/
│   ├── config.py             # paths, schema, seeds, env-overridable settings
│   ├── data/                 # download_data.py, preprocessing.py
│   ├── features/             # build_features.py  (ColumnTransformer)
│   ├── models/               # train.py, evaluate.py, predict.py
│   ├── tracking/             # mlflow_tracking.py
│   └── api/                  # main.py, schemas.py, metrics.py
├── tests/                    # 36 pytest tests (synthetic fixtures, no network)
├── artifacts/                # model.joblib + model_metadata.json (packaged model)
├── reports/                  # figures/, diagrams/, model_comparison.csv, final_report.md/.pdf
├── monitoring/               # prometheus.yml, grafana provisioning + dashboard JSON
├── deployment/kubernetes/    # config.yaml (Namespace+ConfigMap), deployment.yaml, service.yaml
├── .github/workflows/mlops-ci.yml
├── scripts/                  # tasks.ps1, smoke_test.ps1, load_traffic.py, build_eda_notebook.py
├── docs/                     # Windows runbook, GitHub guide, viva Q&A, video script, checklist
├── screenshots/              # evidence (see screenshots/README.md)
├── Dockerfile · docker-compose.yml · Makefile · pyproject.toml
├── requirements.txt          # full dev/training env (pinned direct deps)
├── requirements-serve.txt    # minimal runtime for the Docker image
└── requirements-lock.txt     # exact transitive lock (pip freeze, Linux, Python 3.11)
```

---

## Quick start (local Python)

Requires **Python 3.11**.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m src.data.download_data          # skips if data/raw already has the files
python -m src.data.preprocessing          # -> data/processed/heart_cleveland_clean.csv
python -m src.models.train                # trains, tunes, logs to MLflow, packages best model
pytest -v                                 # 36 tests
uvicorn src.api.main:app --port 8000      # http://localhost:8000/docs
```

`make <target>` (Linux/macOS/CI) and `.\scripts\tasks.ps1 <target>` (Windows) wrap the same commands.

---

## Dataset

* **Source:** UCI Machine Learning Repository, *Heart Disease*, id 45, DOI [10.24432/C52P4X](https://doi.org/10.24432/C52P4X), licence CC BY 4.0. Page: https://archive.ics.uci.edu/dataset/45/heart+disease
* **File used:** `processed.cleveland.data`. It has 303 rows and 14 comma-separated numeric attributes with no header, and missing values are written as `?`. The UCI `WARNING` file states that the raw `cleveland.data` is corrupted and the processed file is usable.
* **Target:** `num` (0–4) is collapsed to `target = 1 if num > 0`, meaning presence of >50% vessel narrowing. That gives 164 negatives vs 139 positives (45.9% positive).
* **Missing values:** `ca` 4, `thal` 2. They are imputed inside the model pipeline, fitted on training data only.
* **Acquisition:**
  * Automated: `python -m src.data.download_data` downloads `heart+disease.zip`, extracts it, and writes `data/raw/download_manifest.json` with SHA-256 checksums.
  * Manual: download from the UCI page, then run `python -m src.data.download_data --from-local <zip or extracted folder>`. The files are copied unchanged and checksummed the same way. The committed raw data came in this way.

Column dictionary and value domains: [`data/README.md`](data/README.md).

---

## Training and MLflow

`python -m src.models.train` runs, for each of Logistic Regression, Random Forest and XGBoost:

1. **Baseline:** default parameters, 5-fold stratified CV, then fit on train and score test.
2. **Tuning:** `GridSearchCV` (LR 16, RF 36, XGB 24 candidates). Each candidate is logged as a nested MLflow run.
3. **Selection** by the CV rule above, then **packaging** to `artifacts/model.joblib`. The saved object is the full `Pipeline`, preprocessing included. The model is also registered in MLflow as `heart-disease-classifier`.

Each run logs parameters, CV metrics (mean/std), test metrics, confusion-matrix and ROC plots, feature importances, CV result tables, and the MLflow model (with signature and input example). The config is local and reproducible: a `sqlite:///mlflow.db` backend and an `./mlartifacts` artifact store. Both can be overridden with `MLFLOW_TRACKING_URI` and `MLFLOW_ARTIFACT_ROOT`.

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # open http://localhost:5000
```

`python -m src.models.train --quick` uses tiny grids; CI uses it.

---

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness: always 200 while the process runs; reports model status |
| GET | `/ready` | Readiness: 200 only when the model is loaded, else 503 |
| GET | `/metrics` | Prometheus metrics |
| POST | `/predict` | Validated features → prediction + probability |
| GET | `/docs` | Swagger UI |

**Request schema.** All 13 fields are required and unknown fields are rejected:

| Field | Type / allowed values | Field | Type / allowed values |
|---|---|---|---|
| `age` | int 1–120 | `thalach` | number 50–250 |
| `sex` | 0, 1 | `exang` | 0, 1 |
| `cp` | 1, 2, 3, 4 | `oldpeak` | number 0–10 |
| `trestbps` | number 50–250 | `slope` | 1, 2, 3 |
| `chol` | number 50–700 | `ca` | int 0–3 |
| `fbs` | 0, 1 | `thal` | 3, 6, 7 |
| `restecg` | 0, 1, 2 | | |

**Example** (actual output of the packaged model, captured from a local run):

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"age":67,"sex":1,"cp":4,"trestbps":160,"chol":286,"fbs":0,"restecg":2,"thalach":108,"exang":1,"oldpeak":1.5,"slope":2,"ca":3,"thal":3}'
```
```json
{"prediction":1,"prediction_label":"Heart disease","probability":0.9977,"confidence":0.9977,
 "model_name":"logistic_regression","model_version":"1.0.0",
 "disclaimer":"Educational model trained on the UCI Cleveland dataset; not a medical diagnosis."}
```

**Response fields.** `prediction` is the predicted class (threshold 0.5). `probability` is the model's estimated positive-class probability (heart disease). `confidence` is the estimated probability of the predicted class, max(p, 1 − p). Probability calibration was not performed, so neither value should be interpreted as a clinically validated confidence score.

Invalid input (for example `age=-5, cp=9`) returns **HTTP 422** with field-level messages. Unexpected server errors return a generic `{"detail": "Internal server error"}` with no stack trace. Each request is logged as one JSON line (timestamp, request id, endpoint, status, duration, prediction success). Request bodies, and therefore patient values, are never logged.

---

## Testing and linting

```bash
pytest -v --cov=src     # 36 tests: data loading/validation, missing values, preprocessing,
                        # leakage guard, training determinism, selection rules, model I/O,
                        # prediction output, API endpoints, invalid input, metrics
ruff check src tests && ruff format --check src tests
```

Tests use synthetic data that follows the UCI schema, so they need neither the network nor the real dataset.

---

## CI/CD pipeline

`.github/workflows/mlops-ci.yml` runs on push/PR to `main` and on manual dispatch:

| Job | Steps |
|---|---|
| **lint-and-test** | checkout → Python 3.11 (pip cache) → install → `ruff check` → `ruff format --check` → pytest with JUnit + coverage → upload `test-reports` |
| **model-validation** (needs lint-and-test) | data step → preprocessing → `train --quick` with MLflow → **quality gate: test ROC-AUC > 0.80** → inference smoke test → upload `model-artifacts` |
| **docker-build** (needs lint-and-test) | `docker build` → run container → wait for `/ready` → `/health`, valid `/predict`, invalid → 422, `/metrics` → upload logs |

Any lint violation, failing test, failed quality gate, or failing container check fails the workflow.

**Status: ✅ passing.** Run #1 (commit `fdb3a97`, 20 Dec 2026): all 3 jobs green in 2m 28s, 3 artifacts uploaded ([`screenshots/16_github_actions_success.png`](screenshots/16_github_actions_success.png)). Failure behaviour was also demonstrated: a deliberate lint error on a throwaway branch made run #6 fail at the lint step and skip the downstream jobs ([`screenshots/16c_github_actions_failure.png`](screenshots/16c_github_actions_failure.png)).

---

## Docker

```bash
docker build -t heart-disease-api:1.0.0 .
docker run -d --name heart-api -p 8000:8000 heart-disease-api:1.0.0
docker ps                                  # STATUS should show (healthy) after ~20 s
curl http://localhost:8000/health
```

The image uses a multi-stage build on `python:3.11-slim`, installs only `requirements-serve.txt`, runs as non-root UID 10001, ships the trained model, and has a `HEALTHCHECK` on `/ready`. It runs one uvicorn worker per container, because the Prometheus counters live in process memory; scale out with replicas instead. Status: ✅ **verified twice**: by the CI `docker-build` job (run #1) and locally on Docker Desktop (Windows). Evidence: build, running container, Swagger 200 response, smoke test (valid prediction + HTTP 422), metrics and JSON logs in `screenshots/08`–`11c`.

---

## Kubernetes

Tested target: Docker Desktop Kubernetes (Minikube works too).

```bash
docker build -t heart-disease-api:1.0.0 .
# Minikube only:  minikube image load heart-disease-api:1.0.0
kubectl apply -f deployment/kubernetes/
kubectl -n heart-disease rollout status deployment/heart-disease-api
kubectl -n heart-disease get deploy,pods,svc -o wide
curl http://localhost:8080/health           # LoadBalancer (Docker Desktop maps EXTERNAL-IP to localhost)
# Minikube: run `minikube tunnel` in another terminal and use the EXTERNAL-IP shown by `kubectl get svc`
```

The manifests define: a `heart-disease` namespace; a ConfigMap; a Deployment with 2 replicas, a zero-downtime RollingUpdate, requests of 100m/256Mi and limits of 500m/512Mi, startup/readiness probes on `/ready` and a liveness probe on `/health`, plus a non-root, read-only root filesystem with all capabilities dropped; and a **LoadBalancer** Service on port 8080 (Docker Desktop assigns `EXTERNAL-IP: localhost`; the allocated NodePort is pinned to 30080 for Prometheus). Status: ✅ **verified on Docker Desktop Kubernetes** (kubeadm, v1.36.1, single node): rollout complete, 2/2 replicas Running, probes and limits as specified, smoke tests via NodePort `localhost:30080` and via the LoadBalancer `localhost:8080` (valid prediction + HTTP 422). Evidence: `screenshots/12`–`13c`.

---

## Monitoring

```bash
copy .env.example .env      # Windows  (Linux: cp) – then set GRAFANA_ADMIN_PASSWORD
docker compose up -d --build
python scripts/load_traffic.py --n 300     # synthetic traffic, ~10% invalid
```

* Prometheus at http://localhost:9090 scrapes the compose API, plus the Kubernetes NodePort via `host.docker.internal:30080`.
* Grafana at http://localhost:3000 (anonymous viewer access, or admin with your `.env` password) has the provisioned **"Heart Disease API"** dashboard. It shows request volume, responses by status code, p50/p95/p99 latency, error rate, prediction outcomes, predicted-class mix and mean predicted probability.
* Metrics: `api_requests_total`, `api_request_duration_seconds`, `api_requests_in_progress`, `model_predictions_total{outcome}`, `model_predicted_class_total`, `model_prediction_probability`, `model_loaded`, `model_info`.
* **Drift:** the predicted-class mix and probability distribution are lightweight model-level signals; a sustained shift away from the training positive rate (45.9%) is worth investigating. Full input-drift detection would compare live feature distributions with the training data (PSI/KS tests, or Evidently), which is out of scope here.

Status: ✅ **verified locally** with Docker Compose. Prometheus collected the API metrics (`sum by (status_code) (rate(api_requests_total[1m]))` returned about 6.8 req/s of 200s and 0.5 req/s of 422s under synthetic load), and the Grafana dashboard showed model loaded = 1, 766 requests, p95 latency of about 96 ms and a 7.5% error rate. That error rate is the intentional ~10% invalid `/predict` traffic. Evidence: `screenshots/14`–`15b`.

---

## Reproducibility

* Fixed seed (42) for the split, the CV folds and every model. Two consecutive full training runs gave identical metrics.
* Python 3.11; direct dependencies pinned in `requirements*.txt`; full lock in `requirements-lock.txt`.
* Raw data is committed together with its SHA-256 manifest, so preprocessing can be checked against the original bytes.
* A clean-environment test passed: fresh venv → `pip install -r requirements.txt` → lint → tests → data → train → predict.
* `model_metadata.json` records the library versions, git commit, parameters, metrics and selection rule. `git_commit` reads "unknown" until the repo has a commit; retrain after your first commit to fill it in.

Step-by-step guide: [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## Limitations

* Small dataset (303 rows, 61 test rows), so metric confidence intervals are wide.
* Single-centre data from 1988 (Cleveland Clinic), heavily male (68%), so it may not generalise to other populations.
* The decision threshold is a fixed 0.5. A real screening tool would tune it on validation data against an agreed false-negative cost.
* No calibration analysis, fairness audit or clinical validation.
* Monitoring covers service health and prediction mix, not true model performance (live labels are unavailable).

## Further documentation

| Document | Purpose |
|---|---|
| [`docs/WINDOWS_RUNBOOK.md`](docs/WINDOWS_RUNBOOK.md) | Step-by-step on Windows: install, Docker, Kubernetes, monitoring, screenshots |
| [`docs/GITHUB_GUIDE.md`](docs/GITHUB_GUIDE.md) | Create the repo, push, run and screenshot GitHub Actions |
| [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) | Clean-environment reproduction |
| [`docs/VIVA_QA.md`](docs/VIVA_QA.md) | Viva questions and answers |
| [`docs/VIDEO_SCRIPT.md`](docs/VIDEO_SCRIPT.md) | 5–8 minute demo script |
| [`docs/ACCEPTANCE_CHECKLIST.md`](docs/ACCEPTANCE_CHECKLIST.md) | Final acceptance checklist with real status |
| [`screenshots/README.md`](screenshots/README.md) | Evidence checklist |
| [`reports/final_report.md`](reports/final_report.md) | Final report (PDF alongside) |

## License

Code: MIT (see `LICENSE`). Dataset: CC BY 4.0, © the original donors (Janosi, Steinbrunn, Pfisterer, Detrano).
