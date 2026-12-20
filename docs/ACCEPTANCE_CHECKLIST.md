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
| MLflow tracking functional | ✅ | 83 runs + registered model v1 (regenerate locally with `python -m src.models.train`) |
| Final model packaged | ✅ | `artifacts/model.joblib` (full Pipeline) + `model_metadata.json` |
| Reusable preprocessing pipeline saved | ✅ | Inside the joblib Pipeline and the MLflow model |
| requirements.txt validated | ✅ | Clean-venv install test passed (`screenshots/evidence/clean_env_reproducibility.log`) |
| FastAPI app functional | ✅ | Local uvicorn run (`screenshots/evidence/local_api_demo.txt`) + 12 API tests |
| /health, /predict, /metrics working | ✅ | Same evidence |
| Unit tests passing | ✅ | 36 passed (`screenshots/evidence/pytest_output.txt`) |
| Linting passing | ✅ | `ruff check` + `ruff format --check` clean |
| GitHub Actions workflow implemented | ✅ implemented · ⏳ first run | `.github/workflows/mlops-ci.yml`. Push per `docs/GITHUB_GUIDE.md` |
| Docker image built | 🟡 | Dockerfile written; build env cannot pull Docker Hub. Build on your PC (runbook Part C) |
| Docker container tested | 🟡 | Runbook Part C + CI docker-build job |
| Kubernetes manifests implemented | ✅ | `deployment/kubernetes/` (YAML parsed and checked) |
| Kubernetes deployment verified | 🟡 | Blocker: no cluster in the build env. Runbook Part D on Docker Desktop |
| Prometheus metrics collected | ✅ endpoint · 🟡 Prometheus server | `/metrics` verified locally; Prometheus via compose on your PC (Part E) |
| Grafana dashboard verified | 🟡 | Provisioned dashboard JSON; verify in Part E |
| Architecture diagrams | ✅ | `reports/diagrams/*.mmd` + PNG |
| README completed | ✅ | Add the GitHub URL after pushing |
| 10-page final report | ✅ draft · ⏳ screenshots | `reports/final_report.md` + PDF; screenshot slots marked *pending* |
| Genuine screenshots | ⏳ | `screenshots/README.md` |
| Video script | ✅ | `docs/VIDEO_SCRIPT.md` |
| Clean environment reproducibility test | ✅ | `screenshots/evidence/clean_env_reproducibility.log` |
| Viva preparation | ✅ | `docs/VIVA_QA.md` |
