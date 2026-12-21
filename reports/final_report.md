<div class="titlepage">

# End-to-End ML Model Development, CI/CD and Production Deployment

## Heart Disease Risk Classification on the UCI Cleveland Dataset

**Course:** Machine Learning Operations (AIMLCZG523) · **Assignment:** 01 (50 marks)

**Programme:** M.Tech Artificial Intelligence and Machine Learning, BITS Pilani WILP

**Student:** LIKHITH B A · **BITS ID:** 2025AA05017 · **Email:** 2025aa05017@wilp.bits-pilani.ac.in

**GitHub repository:** https://github.com/likhithba/name-it-heart-disease-mlops

**Date:** December 2026

</div>

**Abstract.** This report describes a production-oriented MLOps system that predicts presence of heart disease from 13 clinical attributes of the UCI Heart Disease (Cleveland) dataset. The 303 official records were acquired with checksum provenance, validated and cleaned. Logistic Regression, Random Forest and XGBoost were each trained inside a leakage-free scikit-learn pipeline, cross-validated and tuned by grid search, with all 83 runs tracked in MLflow. Selection used cross-validation only, prioritising ROC-AUC and, for near-ties, recall. The chosen model is a class-balanced L2 logistic regression: CV ROC-AUC 0.908, and on the held-out test set ROC-AUC 0.959 and recall 0.964 (1 false negative in 61 patients). The packaged pipeline is served by a validated FastAPI service with JSON logging and Prometheus metrics. It is containerised with Docker, tested and built by a three-job GitHub Actions workflow, deployed to Kubernetes with probes and resource limits, and monitored with Prometheus and Grafana. The model is educational and not a clinical diagnostic tool.

## 1. Introduction and problem statement

Cardiovascular disease is a leading cause of death, and risk models built from routine measurements are a classic ML application. The assignment asks for more than a model: the full lifecycle, i.e. reproducible data handling, tracked experiments, automated testing, CI/CD, containerisation, orchestration and monitoring. The task is binary classification: given 13 attributes (demographics, chest-pain type, blood pressure, cholesterol, ECG and exercise-test results, fluoroscopy and thallium findings), predict whether angiographic disease is present (`num > 0`). Because a missed case (false negative) is costlier than a false alarm in a screening setting, recall is weighed explicitly in model selection.

## 2. Dataset description

The data is the UCI Machine Learning Repository *Heart Disease* dataset (id 45, DOI 10.24432/C52P4X, CC BY 4.0). We use `processed.cleveland.data`: 303 patients, 14 numeric attributes, no header, missing values encoded as `?`. The archive's own `WARNING` file states that the raw `cleveland.data` is corrupted while the processed file is usable. The other three sites have far more missing values, so they were not mixed in. The official archive was downloaded from the UCI page and imported byte-for-byte with `src/data/download_data.py --from-local`. That script records SHA-256 checksums in `data/raw/download_manifest.json` (it can also download automatically). The target `num` (0–4) was binarised to presence (1–4) vs absence (0), giving 164 negatives and 139 positives.

| Group | Attributes |
|---|---|
| Numeric (6) | age, trestbps (resting BP), chol, thalach (max heart rate), oldpeak (ST depression), ca (vessels 0–3) |
| Categorical (7) | sex, cp (chest pain 1–4), fbs, restecg (0–2), exang, slope (1–3), thal (3/6/7) |
| Target | num → target = 1 if num > 0 |

## 3. Exploratory data analysis

The executed notebook `notebooks/01_exploratory_data_analysis.ipynb` covers shape, schema, summary statistics, missing values, duplicates, class balance, histograms, boxplots, correlations, categorical disease rates and pairwise relationships. All findings below are taken from its outputs.

* **Quality:** 6 missing values (`ca` 4, `thal` 2) in 6 rows; no duplicates. The IQR rule flags a few extreme but plausible values (e.g. cholesterol 564), which were kept.
* **Balance:** 45.9% positive (ratio 1.18), so the imbalance is mild. Splits and CV are stratified, and class weighting is a tuning option.
* **Signals:** the strongest associations with the target are thal (r = 0.53), ca (0.46), exang (0.43), oldpeak (0.43), thalach (−0.42) and cp (0.41). Disease rates: asymptomatic chest pain 73% vs 18–30% for other types; exercise angina 77% vs 31%; vessel count 0 → 3 gives 26% → 85%. Cholesterol (r = 0.09) and fasting blood sugar (0.03) are weak.
* **Relationships:** max heart rate decreases with age (r = −0.39) and with ST depression (−0.34). No feature is redundant enough to drop.

<div class="figrow">

![Target distribution](figures/eda_target_distribution.png){width=49%}
![Correlation heatmap](figures/eda_correlation_heatmap.png){width=40%}

</div>

![Categorical features by diagnosis class](figures/eda_categorical_vs_target.png){width=82%}

## 4. Data preprocessing and feature engineering

Cleaning (`src/data/preprocessing.py`) is deterministic and learns nothing from the data. It attaches the documented column names, turns `?` into NaN, checks every column against its documented domain (failing loudly on violations), binarises the target and removes exact duplicates. Everything that *learns* statistics lives in a single `ColumnTransformer` (`src/features/build_features.py`):

* numeric → median imputation → standard scaling (needed for regularised logistic regression, harmless for trees);
* categorical → most-frequent imputation → one-hot encoding (`drop="if_binary"`, `handle_unknown="ignore"`). The codes are nominal, so treating them as numbers would impose a false order. `restecg = 1` appears in only 4 patients, so some CV folds never see it, and `ignore` handles that safely.

**Leakage prevention:** a stratified 80/20 split (242/61, seed 42) is made before any fitting. The transformer sits inside each model `Pipeline`, so cross-validation and grid search refit it on every training fold. The test set is never used for tuning or selection. A unit test asserts that the imputation statistics come from training rows only.

## 5. Machine learning model development

Three model families were compared (`src/models/train.py`): **Logistic Regression** (liblinear), **Random Forest** and **XGBoost** (optional model). Each one gets (i) a *baseline* with default parameters, scored by 5-fold stratified CV on the training split and then on the test split, and (ii) a *tuned* version from `GridSearchCV` with 5-fold stratified CV:

| Model | Grid (candidates) |
|---|---|
| Logistic Regression | C ∈ {0.01, 0.1, 1, 10}; penalty L2/L1 (`l1_ratio` 0/1); class_weight ∈ {None, balanced} (16) |
| Random Forest | n_estimators {200, 400}; max_depth {None, 4, 6}; min_samples_leaf {1, 3, 5}; max_features {sqrt, 0.5} (36) |
| XGBoost | n_estimators {100, 300}; max_depth {2, 3, 4}; learning_rate {0.03, 0.1}; subsample {0.8, 1.0} (24) |

**Selection policy (CV only).** Primary criterion: mean CV ROC-AUC, which is threshold-independent. Candidates within 0.01 AUC of the best are treated as tied (differences that small are noise on ~48-patient folds) and the one with higher mean CV recall wins. The same rule is passed to `GridSearchCV` as its `refit` function, so tuning and final selection follow one policy. This mattered: inside the LR grid, the unweighted model led the class-balanced one by only 0.00001 AUC, but the balanced model had much higher recall (0.828 vs 0.774).

## 6. Model evaluation and comparison

| Model | Stage | CV AUC (±sd) | CV Recall | Test Acc | Test Prec | Test Recall | Test F1 | Test AUC | FN / FP |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | baseline | 0.908 (0.018) | 0.774 | 0.869 | 0.813 | 0.929 | 0.867 | 0.960 | 2 / 6 |
| **Logistic Regression** | **tuned ✔** | **0.908 (0.018)** | **0.828** | **0.885** | 0.818 | **0.964** | **0.885** | 0.959 | **1** / 6 |
| Random Forest | baseline | 0.887 (0.034) | 0.774 | 0.885 | 0.818 | 0.964 | 0.885 | 0.936 | 1 / 6 |
| Random Forest | tuned | 0.902 (0.024) | 0.774 | 0.885 | 0.839 | 0.929 | 0.881 | 0.949 | 2 / 5 |
| XGBoost | baseline | 0.863 (0.023) | 0.747 | 0.852 | 0.788 | 0.929 | 0.853 | 0.918 | 2 / 7 |
| XGBoost | tuned | 0.896 (0.018) | 0.783 | 0.885 | 0.862 | 0.893 | 0.877 | 0.951 | 3 / 4 |

Tuned hyper-parameters: LR `C=1, L2, class_weight=balanced`; RF `400 trees, max_depth=6, min_samples_leaf=3, max_features=sqrt`; XGB `100 trees, max_depth=2, learning_rate=0.03, subsample=0.8`.

<div class="figrow">

![Model comparison](figures/model_comparison.png){width=50%}
![ROC curves](figures/roc_curves_tuned.png){width=36%}

</div>

**Discussion.** Tuning helped the ensembles most (XGBoost CV AUC 0.863 → 0.896). The three tuned models are within 0.012 CV AUC, about one fold standard deviation, so no model is decisively better on ranking quality. Logistic regression was selected because it has the best CV AUC *and* clearly the best CV recall, and it's also the simplest and most interpretable. All three reach the same test accuracy (0.885) but make 1, 2 and 3 false negatives respectively, a concrete illustration of why accuracy alone is a poor selection criterion here. The selected model's confusion matrix (TN 27, FP 6, FN 1, TP 27) shows the trade-off we accepted: one missed patient in exchange for six false alarms among 33 healthy patients. Test scores sit above CV scores, which is consistent with the high variance of a 61-patient test set (one positive = 3.6 recall points). The CV estimate is the more trustworthy number.

## 7. MLflow experiment tracking

`src/tracking/mlflow_tracking.py` configures a reproducible local store: a `sqlite:///mlflow.db` backend with a `./mlartifacts` artifact root, both overridable through environment variables. The experiment `heart-disease-classification` contains **83 runs**: 3 baseline runs, 3 tuning parent runs with **76 nested candidate runs**, and 1 final run. Runs record the model name, hyper-parameters, CV mean/std and test accuracy, precision, recall, F1 and ROC-AUC, plus confusion-matrix and ROC plots, feature importances and CV result tables. Each tuned and final run also stores an MLflow model (with signature and input example). The final pipeline is registered as `heart-disease-classifier` v1, and the joblib artifact and metadata are attached to the final run. MLflow 3 serialises scikit-learn models with skops, which rejects untrusted types. The project computes the exact set of types its own trained pipeline needs (tree and XGBoost internals) and whitelists only those, instead of falling back to pickle. UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000`.

<div class="figrow">

![MLflow: 83 runs in heart-disease-classification](../screenshots/05_mlflow_experiments.png){width=50%}
![MLflow: final run artifacts](../screenshots/06_mlflow_model_artifacts.png){width=48%}

</div>

## 8. Model packaging and reproducibility

The selected *fitted Pipeline* (preprocessing + classifier) is saved with joblib to `artifacts/model.joblib` (5 KB). It sits next to `model_metadata.json`, which records library versions, parameters, CV/test metrics, the selection rule, the git commit and intended use. Because the artifact contains the fitted transformer, inference automatically reuses the training-time imputation values, scaling parameters and category vocabulary. `src/models/predict.py` loads the model independently of the notebook, checks for required features, enforces training column order and returns the prediction, label, probability and confidence. Reproducibility measures: a fixed seed (42) everywhere; pinned direct dependencies (`requirements.txt`, `requirements-serve.txt`) plus a full `requirements-lock.txt`; and raw data committed with checksums. Two consecutive full training runs gave identical metrics. A clean-environment test (fresh Python 3.11 venv → install → lint → 36 tests → data → training → prediction) passed (`screenshots/evidence/clean_env_reproducibility.log`).

## 9. CI/CD pipeline and automated testing

**Tests.** 36 pytest tests run on synthetic, schema-conformant fixtures (no network). They cover raw parsing and `?` handling, schema validation, target binarisation, duplicate removal, imputation, scaling, one-hot output, the leakage guard, unseen categories, training determinism, metric computation, both selection rules, model save/load, prediction structure, and the API: valid requests, out-of-domain values, missing and unknown fields, non-JSON bodies, metrics, and the model-missing case (503 without a stack trace). Ruff enforces PEP 8, import order, bug-prone patterns and formatting. Local result on the student's machine: 36 passed, ruff clean.

![pytest and ruff on the student's machine](../screenshots/07_pytest_results.png){width=58%}

**Workflow** (`.github/workflows/mlops-ci.yml`, triggered on push/PR to main and manually):

| Job | Steps | Uploaded artifacts |
|---|---|---|
| lint-and-test | checkout → Python 3.11 + pip cache → install → `ruff check` → `ruff format --check` → pytest + coverage | JUnit XML, coverage XML |
| model-validation | data step → preprocessing → `train --quick` with MLflow → quality gate (test ROC-AUC > 0.80) → inference smoke test | model, metadata, comparison CSV, plots |
| docker-build | build image → run → wait for `/ready` → `/health`, valid `/predict`, invalid → 422, `/metrics` | container log, responses |

A lint violation, failing test, failed quality gate or failed container check fails the workflow. CI training uses small deterministic grids so it stays fast; the full search is tracked offline in MLflow.

The first run on GitHub (run #1, commit `fdb3a97`) passed all three jobs in 2 min 28 s and uploaded 3 artifacts. To prove the pipeline fails on code errors, a deliberate lint violation was pushed to a throwaway branch: run #6 failed at *Lint and unit tests*, and both downstream jobs were skipped.

<div class="figrow">

![Run #1: all jobs successful](../screenshots/16_github_actions_success.png){width=49%}
![Run #6: deliberate lint error fails the pipeline](../screenshots/16c_github_actions_failure.png){width=49%}

</div>

## 10. Docker containerisation

The `Dockerfile` uses a two-stage build on `python:3.11-slim`. The builder creates a virtualenv with only `requirements-serve.txt`, and the runtime stage copies it in with `src/` and the model artifact. The container runs as non-root UID 10001, exposes port 8000, defines a `HEALTHCHECK` that calls `/ready`, and starts a single uvicorn worker. Prometheus counters are per process, so scaling happens through replicas. `.dockerignore` keeps data, notebooks, tests, MLflow stores and secrets out of the build context. `docker-compose.yml` runs the API together with Prometheus and Grafana. The image build and container behaviour are verified automatically by the CI `docker-build` job, which passed in run #1 (readiness, health, a valid prediction, HTTP 422 on invalid input, and metrics). The service itself was verified end to end with uvicorn: `/health` returned `{"status":"ok","model_loaded":true,...}`, a valid request returned `prediction 1, probability 0.9977`, and an invalid one returned HTTP 422 with field-level messages.

The image was also built and run locally on Docker Desktop (Windows). The smoke test returned a valid prediction and an HTTP 422 for out-of-domain input, and the container log shows Docker's own `HEALTHCHECK` calling `/ready` (screenshots `08`–`11c`):

<div class="figrow">

![Local container: health and valid prediction](../screenshots/11_successful_prediction.png){width=45%}
![Swagger UI: HTTP 200 response from POST /predict](../screenshots/10c_swagger_response.png){width=53%}

</div>

## 11. Kubernetes deployment

Manifests in `deployment/kubernetes/`: `config.yaml` (namespace `heart-disease` + ConfigMap with `LOG_LEVEL`, `MODEL_PATH`), `deployment.yaml` and `service.yaml`. The Deployment runs **2 replicas** with a zero-downtime RollingUpdate (maxUnavailable 0, maxSurge 1), resource requests of 100m CPU / 256 Mi and limits of 500m / 512 Mi. It has a **startup probe** and **readiness probe** on `/ready` (so traffic arrives only once the model is loaded) and a **liveness probe** on `/health`, plus a hardened security context (non-root, read-only root filesystem, all capabilities dropped, RuntimeDefault seccomp). The **Service is `type: LoadBalancer`** on port 8080, as the assignment requires. Docker Desktop emulates the load balancer and reports `EXTERNAL-IP: localhost`, so the API is at `http://localhost:8080`. On Minikube, `minikube tunnel` plays the same role, and a cloud cluster would provision a real external load balancer. The NodePort that Kubernetes allocates underneath is pinned to 30080 so Prometheus can scrape the cluster. Deploy with `kubectl apply -f deployment/kubernetes/`, then verify with `rollout status`, `get deploy,pods,svc` and a prediction through the load balancer.

**Verified deployment** on Docker Desktop Kubernetes (kubeadm, v1.36.1, one node). The rollout completed with 2/2 replicas Running. `kubectl describe` confirms the replicas, the RollingUpdate strategy (0 max unavailable, 1 max surge), the limits and requests, and all three probes. Smoke tests through the NodePort (`localhost:30080`) and then through the **LoadBalancer** (`EXTERNAL-IP localhost`, `http://localhost:8080`) both returned a prediction and an HTTP 422 for invalid input. The pod metrics confirmed the cluster served them, showing the kubelet's probe calls to `/ready` and `/health` (screenshots `12`–`13c`, log `evidence/k8s_loadbalancer_smoke_test.txt`).

![LoadBalancer service: EXTERNAL-IP localhost, 8080:30080](../screenshots/13c_kubernetes_loadbalancer_svc.png){width=66%}

![kubectl get deploy,pods,svc: 2/2 replicas running, NodePort 30080](../screenshots/12_kubernetes_deployment.png){width=78%}

<div class="figrow">

![kubectl describe: replicas, strategy, limits, probes](../screenshots/12b_kubernetes_describe.png){width=49%}
![Smoke test against the Kubernetes NodePort](../screenshots/13_kubernetes_service.png){width=49%}

</div>

## 12. Monitoring and logging

Every request is logged as one JSON line with timestamp, request id, method, endpoint template, status code, duration and prediction success. Request bodies are never logged, so no patient values reach the logs, and unhandled errors return a generic 500. `/metrics` exposes `api_requests_total{method,endpoint,status_code}`, the `api_request_duration_seconds` histogram, `api_requests_in_progress`, `model_predictions_total{outcome}`, `model_predicted_class_total`, the `model_prediction_probability` histogram, `model_loaded` and `model_info`. Prometheus scrapes both the compose service and the Kubernetes NodePort every 5 s. A provisioned Grafana dashboard shows request volume, responses by status, p50/p95/p99 latency, error rate, prediction outcomes, predicted-class mix and mean predicted probability. Metric collection was verified in the running container: the counters matched the smoke test exactly (two 200s and one 422 on `/predict`; `model_predictions_total` success 2, failure 1). Non-API routes such as `/docs` and `/favicon.ico` share the label `unmatched`, which keeps label cardinality bounded.

![Container logs: one JSON line per request, no patient values](../screenshots/11c_container_logs.png){width=72%} **Drift:** the class mix and probability distribution are cheap model-level signals, since a sustained departure from the 45.9% training positive rate warrants investigation. Full input-drift detection (PSI/KS per feature) and performance monitoring with delayed labels are future work.

**Verified locally** with Docker Compose. `scripts/load_traffic.py` sent 2 × 300 synthetic requests (about 10% deliberately invalid: 271 × 200, 29 × 422 per batch). Prometheus returned roughly 6.8 req/s of HTTP 200 and 0.5 req/s of HTTP 422 for `sum by (status_code)(rate(api_requests_total[1m]))`. The Grafana dashboard showed the model loaded, 766 requests in range, p95 latency of about 96 ms, and a 7.5% error rate, which correctly reflects the injected invalid requests.

![Grafana dashboard: volume, status codes, latency, error rate](../screenshots/15_grafana_dashboard.png){width=80%}

![Prometheus query: request rate by status code](../screenshots/14_prometheus_metrics.png){width=52%}

## 13. System architecture

![End-to-end architecture](diagrams/architecture.png){width=100%}

![Inference workflow](diagrams/inference_flow.png){width=100%}

## 14. Results and discussion

The system meets the functional goals. Data acquisition is reproducible and checksummed. The pipeline is leakage-free. Three model families were tuned and compared on CV, with every run in MLflow. The selected logistic regression reaches CV ROC-AUC 0.908 and, on the test set, recall 0.964 and ROC-AUC 0.959. Its packaged pipeline is served by a validated, observable API, and CI, containerisation, orchestration and monitoring are all defined as code. A few engineering findings came out of the work. A consistent selection policy matters: once the same CV-based rule was applied inside grid search, the class-balanced model was chosen, cutting false negatives with no AUC loss. Simple models are competitive on small tabular data. And library defaults change: MLflow 3's skops serialisation required explicit trusted types.

## 15. Limitations

This work has six main limitations. (1) A small sample: 242 training and 61 test rows give wide uncertainty, so a different split could reorder the models. (2) Single-centre 1988 data, 68% male, so generalisation to other populations is unknown and no fairness audit was done. (3) A fixed 0.5 threshold with no probability calibration; a real tool would tune both against an agreed false-negative cost. (4) No external or clinical validation; the model must not be used for medical decisions. (5) Monitoring covers service health and prediction mix, not live accuracy. (6) Deployment and monitoring were verified on a single-node local Kubernetes cluster and a local Docker Compose stack, not on multi-node or cloud infrastructure, and the monitoring load was synthetic.

## 16. Conclusion

The project shows a complete, reproducible ML lifecycle for heart-disease risk classification, from official data acquisition and EDA through tracked, recall-aware model selection to a packaged, tested, containerised, orchestrated and monitored prediction service. The emphasis throughout was on decisions that can be defended: leakage-free pipelines, selection on cross-validation rather than the test set, honest reporting of uncertainty, and no patient data in logs or metrics.

## References

1. Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
2. Detrano, R., et al. (1989). International application of a new probability algorithm for the diagnosis of coronary artery disease. *American Journal of Cardiology*, 64(5), 304–310.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
4. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proc. KDD*.
5. MLflow documentation. https://mlflow.org/docs/latest/
6. FastAPI documentation. https://fastapi.tiangolo.com/
7. Kubernetes documentation: Configure liveness, readiness and startup probes. https://kubernetes.io/docs/
8. Prometheus documentation. https://prometheus.io/docs/ · Grafana documentation. https://grafana.com/docs/

## Appendix: setup and access instructions

Prerequisites: Python 3.11, Git, Docker Desktop with Kubernetes enabled. Full step-by-step guide: `docs/WINDOWS_RUNBOOK.md`.

```
git clone https://github.com/likhithba/name-it-heart-disease-mlops.git && cd name-it-heart-disease-mlops
py -3.11 -m venv .venv ; .venv\Scripts\Activate.ps1 ; pip install -r requirements.txt
python -m src.data.download_data ; python -m src.data.preprocessing   # data (UCI, checksummed)
python -m src.models.train ; mlflow ui --backend-store-uri sqlite:///mlflow.db   # train + MLflow UI :5000
pytest -v ; ruff check src tests                                       # tests and lint
docker build -t heart-disease-api:1.0.0 . ; docker run -d -p 8000:8000 heart-disease-api:1.0.0   # API :8000/docs
kubectl apply -f deployment/kubernetes/ ; kubectl -n heart-disease get deploy,pods,svc   # API :8080 (LoadBalancer)
copy .env.example .env ; docker compose up -d ; python scripts/load_traffic.py   # Prometheus :9090, Grafana :3000
```
**Access (local testing):** `POST http://localhost:8080/predict` (Kubernetes) or `:8000` (Docker), with the 13-field JSON body shown in Swagger at `/docs`.
