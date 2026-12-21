<div class="titlepage">

# End-to-End ML Model Development, CI/CD and Production Deployment

## Heart Disease Risk Classification on the UCI Cleveland Dataset

**Course:** Machine Learning Operations (AIMLCZG523) · **Assignment:** 01 (50 marks)

**Programme:** M.Tech Artificial Intelligence and Machine Learning, BITS Pilani WILP

**Student:** LIKHITH B A · **BITS ID:** 2025AA05017 · **Email:** 2025aa05017@wilp.bits-pilani.ac.in

**GitHub repository:** https://github.com/likhithba/name-it-heart-disease-mlops

**Date:** December 2026

</div>

**Abstract.** This report presents an end-to-end MLOps workflow for a binary classifier that estimates the presence of heart disease from 13 clinical attributes in the UCI Heart Disease (Cleveland) dataset [1], [2]. Logistic Regression, Random Forest and XGBoost were trained behind a common preprocessing pipeline, tuned by grid search and compared with stratified five-fold cross-validation. A class-weighted logistic regression was selected by a predefined rule: highest cross-validated ROC-AUC, with recall breaking near-ties. It reached a cross-validated ROC-AUC of 0.908 and, on 61 held-out patients, a recall of 0.964 and a ROC-AUC of 0.959. The surrounding system includes MLflow tracking, a FastAPI service, automated tests with GitHub Actions, Docker packaging, a local Kubernetes deployment behind a LoadBalancer, and Prometheus/Grafana monitoring. Every stage was executed and evidenced; the model is educational, not clinically validated.

## 1. Introduction and problem statement

A model that performs well in a notebook is not yet a usable system. To serve predictions reliably, the data must be reproducible, experiments must be recorded so the chosen model can be justified, preprocessing at prediction time must match training, changes must be tested automatically, and failures must be visible in operation. MLOps practices address these needs, and this assignment asks for them end to end.

The report therefore separates the **model**, the fitted scikit-learn pipeline of preprocessing plus classifier, from the **application** that makes it usable: the validated API, container image, CI pipeline, Kubernetes deployment and monitoring. The learning task is to predict whether angiographic heart disease is present (`num > 0`) from 13 routine attributes. In screening, a false negative is costlier than a false alarm, so recall is considered explicitly in model selection. The project is an educational exercise and makes no clinical claim.

## 2. Dataset description

The data is the UCI *Heart Disease* dataset (id 45, donated 1988, CC BY 4.0) [1], collected for the study by Detrano et al. [2]. Only `processed.cleveland.data` was used: 303 patients, 14 numeric attributes, missing values coded `?`. It has 6 missing values, against 782, 698 and 273 in the Hungarian, VA Long Beach and Swiss files, and the archive's `WARNING` file states that the raw `cleveland.data` is corrupted. The official archive was imported unchanged with `python -m src.data.download_data --from-local` (the script can also download it directly), which records SHA-256 checksums in `data/raw/download_manifest.json`. The target `num` (0–4) was binarised into presence (1–4) and absence (0): 139 positive and 164 negative cases.

::: tabcap
Table 1. Input attributes and target.
:::

| Group | Attributes |
|---|---|
| Numeric (6) | age, trestbps (resting blood pressure), chol (serum cholesterol), thalach (maximum heart rate), oldpeak (exercise ST depression), ca (vessels coloured by fluoroscopy, 0–3) |
| Categorical (7) | sex, cp (chest-pain type 1–4), fbs (fasting blood sugar > 120 mg/dl), restecg (0–2), exang (exercise angina), slope (1–3), thal (3/6/7) |
| Target | target = 1 if num > 0, otherwise 0 |

## 3. Exploratory data analysis

All figures below come from the executed notebook `notebooks/01_exploratory_data_analysis.ipynb`, which also covers distributions, outliers and pairwise relationships.

**Data quality and balance.** Six values are missing (`ca` 4, `thal` 2), each in a different row, and there are no duplicates. Imputation was preferred to dropping rows because it keeps every patient and can be learned from training data alone (Section 4). Extreme but plausible values flagged by the interquartile-range rule, such as cholesterol 564 mg/dl, were kept. With 45.9% positives (ratio 1.18) the imbalance is mild, so stratified splitting suffices, and class weighting was left to the tuner.

**Feature relationships.** In the Pearson matrix (Figure 1b), the attributes most associated with the target are `thal` (r = 0.53), `ca` (0.46), `exang` (0.43), `oldpeak` (0.43), `thalach` (−0.42) and `cp` (0.41); cholesterol (0.09) and fasting blood sugar (0.03) are weak. Pearson correlation measures *linear* association between numerical variables, however. `cp`, `thal`, `slope` and `restecg` are nominal codes with no meaningful order, so their coefficients depend on an arbitrary coding and should be interpreted cautiously. The disease-rate plots (Figure 2) are more informative for them. Asymptomatic chest pain has a 73% disease rate against 18–30% for other types, exercise-induced angina 77% against 31%, and the rate rises from 26% with no coloured vessels to 85% with three. These are associations in this sample, not causal effects. Among inputs, maximum heart rate falls with age (r = −0.39) and with ST depression (−0.34); the largest inter-feature correlation is 0.58 (`slope`–`oldpeak`), so no feature was dropped as redundant.

<div class="figrow">

![](../reports/figures/eda_target_distribution.png){width=49%}
![](../reports/figures/eda_correlation_heatmap.png){width=39%}

</div>

::: figcap
Figure 1. (a) Original and binarised target distribution. (b) Pearson correlation matrix; coefficients for nominal codes are indicative only.
:::

![Figure 2. Patient counts by diagnosis for each categorical attribute.](../reports/figures/eda_categorical_vs_target.png){width=66%}

## 4. Data preprocessing and feature engineering

Steps are divided by whether they *learn* from data. Cleaning (`src/data/preprocessing.py`) learns nothing, so it runs before splitting: it assigns documented column names, converts `?` to missing, validates every attribute against its documented domain, binarises the target and removes duplicates. Every step that estimates a statistic sits in one `ColumnTransformer` [3], [4] (`src/features/build_features.py`):

* **Numeric:** median imputation, then standardisation. The regularisation penalty of logistic regression acts on coefficient size, which depends on feature scale, so unscaled cholesterol (hundreds of mg/dl) and oldpeak (0–6) would be penalised unequally. Trees are unaffected, so one shared transformer keeps the comparison fair.
* **Categorical:** most-frequent imputation, then one-hot encoding (`drop="if_binary"`), which gives each category its own effect without imposing an order. `handle_unknown="ignore"` is needed because `restecg` = 1 occurs in only four patients and is absent from some training folds.

**Leakage prevention.** A stratified 80/20 split (242/61 patients, seed 42) is made before any fitting. Because the transformer is inside each model's `Pipeline`, cross-validation and grid search refit it on every training fold, so validation data never shapes imputation values, scaling or category vocabulary; a unit test checks this. The test set is used only for final reporting, and the same fitted pipeline is later served, so training and inference cannot diverge.

## 5. Machine learning model development

Three families were compared (`src/models/train.py`): **Logistic Regression** (liblinear), **Random Forest** and **XGBoost** [5], each as a default *baseline* and *tuned* with `GridSearchCV`, all scored by stratified five-fold cross-validation on the training set. With 242 patients, a single validation split would rest on about 48 patients and be highly sample-dependent; five folds give a steadier mean and a standard deviation that shows the remaining uncertainty. Tuning is needed because regularisation strength, class weighting and tree depth control under- and over-fitting, and defaults rarely suit a small dataset.

::: tabcap
Table 2. Hyper-parameter grids (number of candidates in brackets).
:::

| Model | Grid |
|---|---|
| Logistic Regression | C ∈ {0.01, 0.1, 1, 10}; penalty L2 or L1; class_weight ∈ {None, balanced} (16) |
| Random Forest | n_estimators {200, 400}; max_depth {None, 4, 6}; min_samples_leaf {1, 3, 5}; max_features {sqrt, 0.5} (36) |
| XGBoost | n_estimators {100, 300}; max_depth {2, 3, 4}; learning_rate {0.03, 0.1}; subsample {0.8, 1.0} (24) |

In code, the penalty is chosen via `l1_ratio` ∈ {0, 1}: scikit-learn 1.9.1 deprecates `penalty` and documents `l1_ratio=0` as pure L2 and `1` as pure L1. A review check confirmed that `l1_ratio=1` with liblinear yields the sparse coefficients typical of L1.

**Selection policy** (fixed in advance, cross-validation results only): (1) *primary*: highest mean cross-validated ROC-AUC, a threshold-independent measure of ranking quality; (2) *near-tie tolerance*: models within 0.01 of the best count as tied, since smaller gaps are within fold noise; (3) *secondary*: among tied models, highest mean cross-validated recall, so fewer diseased patients are missed. The same rule is the `refit` function of `GridSearchCV`, so tuning and the final choice follow one policy. This mattered: in the logistic-regression grid the unweighted model led the class-balanced one by only 0.00001 ROC-AUC, but the balanced model had much higher recall (0.828 against 0.774).

## 6. Model evaluation and comparison

::: tabcap
Table 3. Cross-validated (training set) and held-out test results. Values verified against `reports/model_comparison.csv`.
:::

| Model | Stage | CV ROC-AUC (sd) | CV recall | Test acc. | Test prec. | Test recall | Test F1 | Test ROC-AUC | FN / FP |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | baseline | 0.908 (0.018) | 0.774 | 0.869 | 0.813 | 0.929 | 0.867 | 0.960 | 2 / 6 |
| **Logistic Regression** | **tuned, selected** | **0.908 (0.018)** | **0.828** | **0.885** | 0.818 | **0.964** | **0.885** | 0.959 | **1** / 6 |
| Random Forest | baseline | 0.887 (0.034) | 0.774 | 0.885 | 0.818 | 0.964 | 0.885 | 0.936 | 1 / 6 |
| Random Forest | tuned | 0.902 (0.024) | 0.774 | 0.885 | 0.839 | 0.929 | 0.881 | 0.949 | 2 / 5 |
| XGBoost | baseline | 0.863 (0.023) | 0.747 | 0.852 | 0.788 | 0.929 | 0.853 | 0.918 | 2 / 7 |
| XGBoost | tuned | 0.896 (0.018) | 0.783 | 0.885 | 0.862 | 0.893 | 0.877 | 0.951 | 3 / 4 |

Selected hyper-parameters: Logistic Regression `C=1`, L2 penalty, `class_weight=balanced`. Random Forest: 400 trees, `max_depth=6`, `min_samples_leaf=3`, `max_features=sqrt`. XGBoost: 100 trees, `max_depth=2`, `learning_rate=0.03`, `subsample=0.8`.

<div class="figrow">

![](../reports/figures/model_comparison.png){width=50%}
![](../reports/figures/roc_curves_tuned.png){width=36%}

</div>

::: figcap
Figure 3. (a) Test-set metrics of the tuned models. (b) Test-set ROC curves of the tuned models.
:::

**Interpretation.** Tuning helped the ensembles most (XGBoost cross-validated ROC-AUC 0.863 → 0.896). For logistic regression the grid kept the default `C=1` and L2 penalty and changed only the class weighting, raising cross-validated recall from 0.774 to 0.828 at equal ROC-AUC. The tuned models lie within 0.012 ROC-AUC, about one fold standard deviation, so none ranks patients clearly better. Logistic regression was selected for the highest cross-validated ROC-AUC *and* clearly the highest recall; it is also the simplest and most interpretable. Accuracy cannot separate the models: all three reach 0.885 on the test set but miss one, two and three diseased patients. The selected model (27 TN, 6 FP, 1 FN, 27 TP) trades one missed patient for six false alarms among 33 healthy patients.

Test scores exceed cross-validated scores, but this does not mean better generalisation. The test set is one sample of 61 patients (28 positive), so a single patient moves test recall by 3.6 points and another split could give lower figures. The cross-validated mean, averaged over five samples, remains the more reliable estimate.

## 7. MLflow experiment tracking

MLflow [6] (`src/tracking/mlflow_tracking.py`) uses a local SQLite backend and artifact store, both overridable by environment variables. A full training run creates the experiment `heart-disease-classification` with **83 runs**, confirmed by querying the store and visible in the UI on the student's machine (Figure 4a): 3 baseline, 3 tuning parents, 76 nested candidates (16 + 36 + 24) and 1 final run. **Baseline** runs log parameters, cross-validated mean and standard deviation of accuracy, precision, recall, F1 and ROC-AUC, test metrics, and confusion-matrix and ROC plots. **Tuning parents** add the grid, best parameters, feature importances, the cross-validation table and the tuned pipeline as an MLflow model with signature. **Candidate** runs log only their parameters and cross-validated metrics; per-candidate plots were omitted to keep the store manageable. The **final** run logs the selection rule, comparison plots, the joblib artifact and metadata (Figure 4b), and registers the pipeline as `heart-disease-classifier` version 1. As MLflow 3's skops serialisation rejects untrusted types, the code whitelists exactly those its own pipeline needs rather than using pickle.

<div class="figrow">

![](../screenshots/05_mlflow_experiments.png){width=50%}
![](../screenshots/06_mlflow_model_artifacts.png){width=48%}

</div>

::: figcap
Figure 4. (a) MLflow runs list (83 matching runs) on the student's machine. (b) Artifacts of the final run.
:::

## 8. Model packaging and reproducibility

The selected pipeline, fitted preprocessing included, is saved with joblib as `artifacts/model.joblib` (5 KB), with `model_metadata.json` recording library versions, parameters, metrics, selection rule, git commit and intended use. `src/models/predict.py` and the API pass raw attributes to this object, so training-time imputation, scaling and category vocabulary are applied automatically, independently of the notebook.

The API returns the predicted class (threshold 0.5), a `probability` and a `confidence`. The probability returned by the API represents the model's estimated positive-class probability. Since probability calibration was not performed, it should not be interpreted as a clinically validated confidence score. `confidence` is the estimated probability of the predicted class, max(p, 1 − p), and is likewise uncalibrated.

Reproducibility rests on a fixed seed (42) for split, folds and estimators; pinned direct dependencies in `requirements.txt` and `requirements-serve.txt`; a full `requirements-lock.txt` (a Linux `pip freeze`, hence platform-specific); and raw data committed with checksums. Three checks were executed: (1) two consecutive full trainings in the build environment gave identical metrics; (2) a fresh Python 3.11 environment built from `requirements.txt` passed lint, the 36 tests, data preparation, quick-mode training and a prediction (`screenshots/evidence/clean_env_reproducibility.log`); (3) full retraining on the student's Windows PC reproduced every value in Table 3 except the tuned XGBoost cross-validation figures (ROC-AUC 0.8960 against 0.8946, identical parameters and test metrics), an ordinary cross-platform floating-point difference. The pipeline is therefore rebuildable, though bit-identical results across platforms are not guaranteed.

## 9. CI/CD pipeline and automated testing

Continuous integration lints, tests and rebuilds every change in a clean environment. The **36 pytest tests** use small synthetic, schema-conformant records, so they need neither network nor real data. They cover parsing, validation, binarisation, imputation, scaling, encoding, the leakage guard, unseen categories, determinism, metrics, both selection rules, model I/O, predictions and the API (valid, out-of-domain, missing, unknown and non-JSON input, metrics, and HTTP 503 without a stack trace when no model is loaded). Ruff enforces PEP 8, import order, bug-prone patterns and formatting (`pyproject.toml`). On the student's machine all 36 tests passed with ruff clean (Figure 5).

![Figure 5. pytest and ruff results on the student's machine.](../screenshots/07_pytest_results.png){width=42%}

::: tabcap
Table 4. GitHub Actions workflow `.github/workflows/mlops-ci.yml` [9] (triggered on push or pull request to `main`, and manually).
:::

| Job | Steps | Uploaded artifacts |
|---|---|---|
| lint-and-test | checkout → Python 3.11 with pip cache → install → `ruff check` → `ruff format --check` → pytest with coverage | JUnit XML, coverage XML |
| model-validation | data step → preprocessing → `train --quick` with MLflow → quality gate (test ROC-AUC > 0.80) → inference smoke test | model, metadata, comparison table, plots |
| docker-build | build image → run container → wait for `/ready` → `/health`, valid `/predict`, invalid input → 422, `/metrics` | container log, responses |

The later jobs run only after lint and tests pass; CI training uses reduced deterministic grids, while the full search is run offline and tracked in MLflow. Run #1 (commit `fdb3a97`) passed all three jobs in 2 min 28 s and uploaded three artifacts. To demonstrate failure behaviour, a deliberate lint violation on a temporary branch made run #6 fail in the *Lint and unit tests* job, skipping both dependent jobs (Figure 6).

<div class="figrow">

![](../screenshots/16_github_actions_success.png){width=49%}
![](../screenshots/16c_github_actions_failure.png){width=49%}

</div>

::: figcap
Figure 6. (a) Run #1: all three jobs successful. (b) Run #6: a deliberate lint error stops the pipeline.
:::

## 10. Docker containerisation

A container bundles the API code, model, Python runtime and exact dependencies into one image that behaves identically on a laptop, in CI and in a cluster [8]. The two-stage `Dockerfile` (`python:3.11-slim`) builds a virtual environment from `requirements-serve.txt` only, keeping training libraries such as MLflow out of the image, then copies it with `src/` and the model into the runtime stage. The container runs as unprivileged UID 10001, exposes port 8000, has a `HEALTHCHECK` on `/ready`, and starts one uvicorn worker, because Prometheus counters live in process memory; capacity scales through replicas. `.dockerignore` excludes data, notebooks, tests, MLflow stores and secrets; `docker-compose.yml` adds Prometheus and Grafana. The image was verified in CI (run #1: readiness, health, valid prediction, HTTP 422, metrics) and locally on Docker Desktop for Windows, where the smoke test passed (Figure 7) and the log shows the health check calling `/ready` (screenshots `08`–`11c`).

<div class="figrow">

![](../screenshots/11_successful_prediction.png){width=45%}
![](../screenshots/10c_swagger_response.png){width=53%}

</div>

::: figcap
Figure 7. (a) Local container: health check and a valid prediction. (b) Swagger UI: HTTP 200 response from `POST /predict`.
:::

## 11. Kubernetes deployment

Docker runs a container; Kubernetes [10] maintains a *desired state*: replicas kept running, failed pods replaced, gradual roll-outs and one load-balanced address. `deployment/kubernetes/` defines a namespace and ConfigMap (`config.yaml`), a Deployment and a Service. The Deployment runs **two replicas** with a rolling update (maxUnavailable 0, maxSurge 1), so capacity never drops during updates. Each pod requests 100m CPU / 256 MiB and is limited to 500m / 512 MiB, letting the scheduler place pods safely and preventing resource starvation. Pods run as non-root with a read-only filesystem and no Linux capabilities. Three probes give separate signals: the **startup** probe checks `/ready` every 3 s up to 20 times, allowing time for the model to load before other probes start; the **readiness** probe (`/ready`) removes a pod from the Service, without restarting it, whenever the model is not loaded; the **liveness** probe (`/health`) restarts a pod whose process stops responding.

**Deployment environment.** The cluster was **Docker Desktop Kubernetes** (kubeadm, v1.36.1, single node) on the student's PC, a local deployment, not cloud. The rollout reached 2/2 running replicas, and `kubectl describe` confirmed replicas, strategy, resources and probes (Figures 9, 10a). The Service was first a NodePort, the configuration in which Figures 9 and 10b were captured. Because the assignment requires a load balancer or ingress, it was changed to `type: LoadBalancer` on port 8080 and re-verified: Docker Desktop reports `EXTERNAL-IP: localhost` (Figure 8), and a smoke test on `http://localhost:8080` returned a valid prediction and an HTTP 422, with pod metrics showing the kubelet's probe calls (`screenshots/evidence/k8s_loadbalancer_smoke_test.txt`). The underlying NodePort is fixed at 30080 so Prometheus can reach the cluster.

![Figure 8. LoadBalancer Service: EXTERNAL-IP localhost, port 8080 mapped to NodePort 30080.](../screenshots/13c_kubernetes_loadbalancer_svc.png){width=56%}

![Figure 9. kubectl get deploy,pods,svc: 2/2 replicas running (captured with the initial NodePort Service).](../screenshots/12_kubernetes_deployment.png){width=58%}

<div class="figrow">

![](../screenshots/12b_kubernetes_describe.png){width=49%}
![](../screenshots/13_kubernetes_service.png){width=49%}

</div>

::: figcap
Figure 10. (a) kubectl describe: replicas, strategy, resources and probes. (b) Smoke test through the initial NodePort.
:::

## 12. Monitoring and logging

Each request is logged as one JSON line with timestamp, request id, method, endpoint, status, duration and prediction outcome. Request bodies are never logged, so no patient values appear (Figure 11), and unexpected errors return a generic HTTP 500.

![Figure 11. Container log: one JSON record per request, without patient data.](../screenshots/11c_container_logs.png){width=62%}

`/metrics` exposes Prometheus counters and histograms for requests by method, endpoint and status, latency, in-flight requests, prediction outcomes, predicted-class counts, predicted-probability distribution and model status. **Prometheus** [11] scrapes it every 5 s and stores time series; **Grafana** [12] queries Prometheus and visualises request volume, status codes, p50/p95/p99 latency, error rate, prediction outcomes, class mix and mean probability. In a local Docker Compose run, `scripts/load_traffic.py` sent two batches of 300 synthetic requests (271 valid, 29 invalid each). Prometheus reported about 6.8 req/s of HTTP 200 and 0.5 req/s of HTTP 422 (Figure 13), and Grafana (Figure 12) showed the model loaded, 766 requests, p95 latency of about 96 ms and a 7.5% error rate, below the 9.7% invalid share because always-successful health and probe requests are included. The prediction panels lie below the captured area of Figure 12, and the configured Kubernetes scrape target (NodePort 30080) was not captured separately.

![Figure 12. Grafana dashboard under synthetic load: model status, volume, status codes, latency and error rate.](../screenshots/15_grafana_dashboard.png){width=58%}

![Figure 13. Prometheus query: request rate by HTTP status code.](../screenshots/14_prometheus_metrics.png){width=40%}

This monitors the *service* and the *prediction distribution*, not accuracy (labels are unavailable at prediction time) or input drift. A sustained shift from the 45.9% training positive rate would be a warning sign; per-feature drift tests (PSI, Kolmogorov–Smirnov) and delayed-label performance tracking are future work.

## 13. System architecture

![Figure 14. End-to-end system architecture.](../reports/diagrams/architecture.png){width=80%}

![Figure 15. Inference workflow for one prediction request.](../reports/diagrams/inference_flow.png){width=70%}

## 14. Results and discussion

Each implementation claim above is backed by an output, log or screenshot, or is identified as configuration not separately captured. Three observations stand out. First, a consistently applied selection policy mattered more than the algorithm: the same cross-validation rule inside and across grid searches led to the class-balanced logistic regression, reducing missed positives without losing ranking quality. Second, on small tabular data with largely additive signals, a regularised linear model matched tuned ensembles; given overlapping scores, its selection reflects recall and simplicity, not clear superiority. Third, verifying each stage by execution exposed issues that configuration review alone would miss (MLflow 3's stricter serialisation, a deprecated scikit-learn parameter, and an initial Service type that did not meet the exposure requirement), all corrected before submission.

## 15. Limitations

The main limitations are as follows. (1) **Sample size:** 242 training and 61 test patients give wide uncertainty, and another split could reorder the models. (2) **Population:** single-centre data collected before 1988, 68% male, so generalisation is unknown and fairness was not assessed. (3) **Probabilities:** uncalibrated, with a fixed 0.5 threshold; a real tool would calibrate and set the threshold from an agreed false-negative cost. (4) **Validation:** no external or clinical validation, so the model must not inform medical decisions. (5) **Monitoring:** service health and prediction distribution only, not live accuracy or input drift. (6) **Environment:** verified on a single-node local cluster and local Compose stack with synthetic load, not multi-node or cloud infrastructure.

## 16. Conclusion

The project demonstrates a complete lifecycle for an educational heart-disease classifier: provenance-tracked data, leakage-free preprocessing shared by training and inference, a documented recall-aware selection rule based on cross-validation, and a packaged pipeline served by a validated API that is tested and built automatically, deployed with health probes behind a load balancer, and observed through logs and metrics. The wider lesson is that a trustworthy ML service depends as much on these surrounding practices as on the model, and that each practice becomes credible only once it has been run and its evidence checked.

## References

::: refs

[1] A. Janosi, W. Steinbrunn, M. Pfisterer, and R. Detrano, "Heart Disease," UCI Machine Learning Repository, 1989. [Dataset]. doi: 10.24432/C52P4X.

[2] R. Detrano *et al.*, "International application of a new probability algorithm for the diagnosis of coronary artery disease," *American Journal of Cardiology*, vol. 64, no. 5, pp. 304–310, 1989.

[3] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[4] scikit-learn developers, "User Guide," scikit-learn documentation. [Online]. Available: https://scikit-learn.org/stable/user_guide.html

[5] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining*, 2016, pp. 785–794.

[6] MLflow Project, "MLflow documentation." [Online]. Available: https://mlflow.org/docs/latest/

[7] FastAPI, "FastAPI documentation." [Online]. Available: https://fastapi.tiangolo.com/

[8] Docker Inc., "Docker documentation." [Online]. Available: https://docs.docker.com/

[9] GitHub, "GitHub Actions documentation." [Online]. Available: https://docs.github.com/en/actions

[10] The Kubernetes Authors, "Configure Liveness, Readiness and Startup Probes," Kubernetes documentation. [Online]. Available: https://kubernetes.io/docs/tasks/configure-pod-container/configure-liveness-readiness-startup-probes/

[11] Prometheus Authors, "Prometheus documentation." [Online]. Available: https://prometheus.io/docs/

[12] Grafana Labs, "Grafana documentation." [Online]. Available: https://grafana.com/docs/
:::

## Appendix: setup and access instructions

Prerequisites: Python 3.11, Git, Docker Desktop with Kubernetes (guide: `docs/WINDOWS_RUNBOOK.md`). **Access for local testing:** `POST http://localhost:8080/predict` (Kubernetes) or `:8000/predict` (Docker), with the 13-field JSON body documented in the Swagger UI at `/docs` [7].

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
