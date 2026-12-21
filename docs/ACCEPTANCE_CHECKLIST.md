# Final acceptance checklist (honest status, 20 Dec 2026)

✅ = done and verified by actually running it · 🟡 = implemented, verification must happen on your machine · ⏳ = your action

| Item | Status | Evidence |
|---|---|---|
| Official UCI dataset downloaded | ✅ | Manual download from UCI page, imported with checksums: `data/raw/download_manifest.json` |
| Dataset cleaning and preprocessing | ✅ | `src/data/preprocessing.py`, `data/processed/heart_cleveland_clean.csv`, tests in `tests/test_data.py` |
| Professional EDA | ✅ | Executed notebook + 8 figures in `reports/figures/`, observations from actual outputs |
| ≥ 2 classification models trained | ✅ | LR, RF, XGBoost (`reports/model_comparison.csv`) |
| Cross-validation | ✅ | 5-fold stratified CV, mean ± std logged |
| Hyper-parameter tuning | ✅ | GridSearchCV: 76 candidates, nested MLflow runs |
| Model comparison documented | ✅ | CSV, bar chart, ROC overlay, README, report |
| MLflow tracking functional | ✅ | 83 runs + registered model v1, also reproduced on the student's PC (`screenshots/05`, `06`) |
| Final model packaged | ✅ | `artifacts/model.joblib` (full Pipeline) + `model_metadata.json` |
| Reusable preprocessing pipeline saved | ✅ | Inside the joblib Pipeline and the MLflow model |
| requirements.txt validated | ✅ | Clean-venv install test passed (`screenshots/evidence/clean_env_reproducibility.log`) |
| FastAPI app functional | ✅ | Local uvicorn run (`screenshots/evidence/local_api_demo.txt`) + 12 API tests |
| /health, /predict, /metrics working | ✅ | Same evidence |
| Unit tests passing | ✅ | 36 passed (`screenshots/evidence/pytest_output.txt`) |
| Linting passing | ✅ | `ruff check` + `ruff format --check` clean |
| GitHub Actions workflow implemented | ✅ | Run #1 passed: 3/3 jobs green, 2m 28s (`screenshots/16_github_actions_success.png`) |
| Docker image built | ✅ | CI `docker-build` job + local Docker Desktop build (`screenshots/08`) |
| Docker container tested | ✅ | CI smoke test + local: Swagger 200, smoke test (valid + 422), metrics, JSON logs (`screenshots/09`–`11c`) |
| Kubernetes manifests implemented | ✅ | `deployment/kubernetes/` (YAML parsed and checked) |
| Kubernetes deployment verified | ✅ | Docker Desktop K8s (kubeadm v1.36.1): 2/2 Running, describe, smoke tests via NodePort and **LoadBalancer** (`screenshots/12`–`13c`) |
| Pipeline fails on errors (production-readiness) | ✅ | Deliberate lint error, run #6 red, downstream jobs skipped (`screenshots/16c`) |
| Prometheus metrics collected | ✅ | Compose stack: PromQL rate by status code under load (`screenshots/14`) |
| Grafana dashboard verified | ✅ | Provisioned dashboard with live data (`screenshots/15`) |
| Architecture diagrams | ✅ | `reports/diagrams/*.mmd` + PNG |
| README completed | ✅ | Add the GitHub URL after pushing |
| 10-page final report | ✅ | `reports/final_report.md` + `final_report.pdf`, all evidence embedded |
| Genuine screenshots | ✅ 16 of 16 | All required evidence captured (optional: K8s self-healing, Prometheus targets page) |
| Video script | ✅ | `docs/VIDEO_SCRIPT.md` |
| Clean environment reproducibility test | ✅ | `screenshots/evidence/clean_env_reproducibility.log` |
| Viva preparation | ✅ | `docs/VIVA_QA.md` |
