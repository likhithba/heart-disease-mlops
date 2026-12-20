# Viva preparation: questions and answers

Answers refer to this project's actual code and results. Read the referenced file before the viva so you can point to it.

## Data and EDA
**Q1. Which dataset version did you use, and why that file?**
UCI Heart Disease (id 45), file `processed.cleveland.data`: 303 patients, 14 attributes. It's the standard 14-attribute subset, and UCI's own `WARNING` file says the raw `cleveland.data` is corrupted while the processed file is usable. The other three sites have many more missing values, and combining sites would add a distribution shift. (`data/README.md`)

**Q2. How is the target defined?**
`num` is 0–4 (0 = <50% vessel narrowing, 1–4 = >50%). I binarised it as `target = num > 0`, i.e. presence vs absence, which is what the dataset documentation and most of the literature use. 164 negatives, 139 positives.

**Q3. How did you handle missing values?**
Only 6 values are missing (`ca` 4, `thal` 2), written as `?`. In cleaning I convert `?` to NaN but don't impute. Imputation happens inside the scikit-learn pipeline (median for numeric, most-frequent for categorical), so its statistics are learned from the training folds only.

**Q4. Is the dataset imbalanced?**
Mildly: 45.9% positive, ratio 1.18. I used a stratified split and stratified CV and tried `class_weight="balanced"` as a hyper-parameter. I didn't use SMOTE: the imbalance is mild, and resampling on 242 rows risks overfitting.

**Q5. Which features matter most according to the EDA?**
`thal` (r=0.53), `ca` (0.46), `exang` (0.43), `oldpeak` (0.43), `thalach` (−0.42), `cp` (0.41). Asymptomatic chest pain has a 73% disease rate vs 18–30% for the other types. Cholesterol and fasting blood sugar are weak. Caveat: Pearson correlation on nominal codes like `thal` only indicates association.

## Preprocessing and leakage
**Q6. What is data leakage, and how did you prevent it?**
Leakage means information from the evaluation data influencing training. Prevention here: (1) a split before any fitting; (2) all learned preprocessing (imputer statistics, scaler mean/std, encoder categories) inside a `Pipeline`, so `cross_validate`/`GridSearchCV` refit it per fold; (3) the test set is never used for tuning or model selection. There's a test for this: `test_imputer_statistics_come_from_training_data_only`.

**Q7. Why one-hot encode `cp`, `thal`, `slope`, `restecg`?**
They're nominal codes. `thal` = 3/6/7 doesn't mean 7 is "more" than 3. Feeding the raw numbers would force a linear model into a fake ordering. `drop="if_binary"` keeps one column for binary features. `ca` stays numeric because it's a count (0–3 vessels).

**Q8. Why `handle_unknown="ignore"`?**
`restecg = 1` occurs in only 4 patients, so some CV training folds never see it. Without `ignore`, transforming the validation fold would crash. Unknown categories become all-zero columns. The API also rejects out-of-domain values up front.

**Q9. Why scale features when Random Forest doesn't need it?**
Logistic regression with L1/L2 regularisation does need it: the penalty is scale-dependent. One shared preprocessor keeps the comparison fair and the code simple, and scaling doesn't change tree splits.

## Models, tuning, evaluation
**Q10. Which models did you train, and how were they tuned?**
Logistic Regression, Random Forest, and XGBoost (optional). Each got a default baseline plus `GridSearchCV` with 5-fold stratified CV: LR 16 combinations (C, L1/L2, class weight), RF 36 (trees, depth, leaf size, max features), XGB 24 (trees, depth, learning rate, subsample).

**Q11. How was the final model selected? Why not accuracy?**
On CV only. Primary: mean ROC-AUC, which is threshold-independent and measures ranking quality. Models within 0.01 AUC count as tied (noise on ~48-row folds), and the tie goes to the higher CV recall. The same rule is the `refit` function inside GridSearchCV, so tuning and selection follow one policy. Accuracy hides the error type: all three tuned models have the same test accuracy (0.885) but 1, 2 and 3 false negatives respectively.

**Q12. Why does recall matter?**
A false negative tells a sick person they're fine, which may delay follow-up. A false positive costs an extra test. In a screening setting the first error is worse, so I favour recall while still reporting precision. The trade-off shows here: the selected model has 6 false positives.

**Q13. What were your results?**
Tuned LR (C=1, L2, balanced): CV ROC-AUC 0.908, CV recall 0.828. Test: accuracy 0.885, precision 0.818, recall 0.964, F1 0.885, ROC-AUC 0.959, 1 FN and 6 FP out of 61. RF: CV AUC 0.902. XGB: 0.896.

**Q14. Why did a simple logistic regression beat the ensembles?**
Small data (242 training rows), and informative features that are mostly additive. Ensembles have more variance and gain little without interactions to exploit. All three are within about 0.012 CV AUC, which is small given the fold standard deviation (~0.02), so I wouldn't claim LR is clearly superior. It was preferred on recall and is also simpler and easier to interpret.

**Q15. Why are test scores higher than CV scores?**
The test set is only 61 patients, so its scores vary a lot depending on which patients land in it. One misclassified positive moves recall by 3.6 points. CV averages over 5 folds and is the more reliable estimate. That's why selection used CV.

**Q16. What would you improve?**
Repeated or nested CV for tighter estimates, probability calibration, tuning the decision threshold to a stated FN cost, an external validation dataset, and a fairness check (68% of patients are male).

## MLflow
**Q17. What do you log?**
Experiment `heart-disease-classification`: 83 runs (3 baseline, 3 tuning parents with 76 nested candidates, 1 final). Params, CV mean/std, test metrics, confusion matrices, ROC curves, feature importances, CV tables, the model with signature and input example. The final model is registered as `heart-disease-classifier`. Backend: SQLite; artifacts: `./mlartifacts`.

**Q18. Why nested runs?**
Each grid candidate becomes a child run under its tuning parent. You can compare candidates in the UI without cluttering the top-level list.

**Q19. What was the skops issue?**
MLflow 3 serialises scikit-learn models with skops, which refuses to load any type not explicitly trusted (safer than pickle). Tree and XGBoost internals aren't trusted by default, so logging failed. I compute the exact untrusted types of our own freshly trained pipeline and pass them as `skops_trusted_types`, which keeps the safer format. (`src/tracking/mlflow_tracking.py`)

## Packaging and API
**Q20. How do you guarantee inference uses the same preprocessing as training?**
The artifact is the whole fitted `Pipeline` (ColumnTransformer + classifier), saved with joblib. The API passes raw features; the pipeline applies the stored imputation values, scaler parameters and category vocabulary.

**Q21. How is input validated?**
A Pydantic model with documented domains (e.g. `cp ∈ {1,2,3,4}`, `0 ≤ oldpeak ≤ 10`), all fields required, `extra="forbid"`. Invalid input gets HTTP 422 with field-level errors before the model runs.

**Q22. `/health` vs `/ready`?**
`/health` is liveness: the process is running (always 200). `/ready` is readiness: 200 only if the model loaded, else 503. Kubernetes restarts on failed liveness, and stops routing traffic on failed readiness.

**Q23. How do you avoid leaking patient data or stack traces?**
Request bodies are never logged, only metadata (endpoint, status, latency, request id). Metric labels are route templates and status codes. A global exception handler returns a generic 500.

## Testing and CI/CD
**Q24. What do the tests cover?**
36 tests: raw parsing and `?` → NaN, schema validation, target binarisation, duplicates, imputation, scaling, one-hot output, the leakage guard, unseen categories, training determinism, metric computation, both selection rules, model save/load, prediction output, API valid/invalid/missing/extra fields, metrics, and the no-model case. They use synthetic data, so no network is needed.

**Q25. Describe the CI pipeline.**
Three GitHub Actions jobs: (1) ruff lint and format check, then pytest with JUnit and coverage reports uploaded; (2) model validation: data, quick training with MLflow, a quality gate (test ROC-AUC > 0.80), an inference smoke test, model artifacts uploaded; (3) Docker build, container run, readiness wait, valid/invalid/metrics checks, logs uploaded. Any failure fails the workflow.

**Q26. Why `--quick` in CI?**
To keep CI fast and deterministic. CI checks that the pipeline works and meets a minimum quality bar. The full grid search runs offline and is tracked in MLflow.

## Docker, Kubernetes, monitoring
**Q27. Key Dockerfile choices?**
A multi-stage build on `python:3.11-slim`; only runtime dependencies; non-root UID 10001; the model baked in; `HEALTHCHECK` on `/ready`; one worker per container because Prometheus counters are per process (scale with replicas).

**Q28. Explain your Kubernetes manifests.**
Namespace + ConfigMap (`LOG_LEVEL`, `MODEL_PATH`). Deployment: 2 replicas, RollingUpdate with maxUnavailable 0, requests 100m/256Mi, limits 500m/512Mi, startup and readiness probes on `/ready`, liveness on `/health`, non-root, read-only root filesystem, all capabilities dropped. A LoadBalancer Service on port 8080 (its NodePort pinned to 30080 for Prometheus).

**Q29. How is the service exposed, and how does a LoadBalancer work locally?**
The assignment asks for a Load Balancer or Ingress, so the Service is `type: LoadBalancer` on port 8080. On a cloud cluster (GKE/EKS/AKS) that provisions a real external load balancer. Docker Desktop emulates it by binding the port on the host and reporting `EXTERNAL-IP: localhost`; Minikube needs `minikube tunnel`. Every LoadBalancer Service also gets a NodePort underneath. I pinned it to 30080 so Prometheus can scrape the cluster from outside. An Ingress would add host/path routing and TLS, which one service doesn't need.

**Q30. What do you monitor, and how would you detect drift?**
Request volume, status codes, p50/p95/p99 latency, error rate, prediction success/failure, predicted-class mix, mean predicted probability, and model-loaded state. The class mix and probability distribution are cheap drift signals: a sustained move away from the ~46% training positive rate is a warning. Proper input drift detection would compare live feature distributions with the training data (PSI, KS test, or a tool like Evidently) and track accuracy once true labels arrive.

## Honesty and limitations
**Q31. Is this usable clinically?**
No. 303 patients, one centre, 1988, 68% male, no calibration, no external validation. It's an MLOps exercise, and the API response includes a disclaimer.

**Q32. Which parts did you verify yourself?**
*(Answer truthfully: list what you personally ran on your machine, e.g. Docker, Kubernetes, Grafana, GitHub Actions, with the screenshots as proof.)*
