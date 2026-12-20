# Evidence checklist

Screenshots must come from real runs on your machine (see `docs/WINDOWS_RUNBOOK.md`; the 📸 markers there name each file).
`evidence/` already holds **genuine text logs** captured from runs in the build environment on 20 Dec 2026.

| # | Evidence | File | Status |
|---|---|---|---|
| 1 | Dataset acquisition | `01_dataset_acquisition.png` | ⏳ pending (log: `data/raw/download_manifest.json`) |
| 2 | EDA visualizations | `02_eda_visualizations.png` | ⏳ pending (figures exist in `reports/figures/eda_*.png`) |
| 3 | Model training output | `03_model_training_output.png` | ⏳ pending (log: `evidence/training_output.log`) |
| 4 | Model comparison | `04_model_comparison.png` | ⏳ pending (`reports/model_comparison.csv`, `reports/figures/model_comparison.png`) |
| 5 | MLflow experiment dashboard | `05_mlflow_experiments.png` | ⏳ pending, run `mlflow ui` after training |
| 6 | MLflow model artifacts | `06_mlflow_model_artifacts.png` | ⏳ pending |
| 7 | Pytest results | `07_pytest_results.png` | ⏳ pending (log: `evidence/pytest_output.txt`, 36 passed) |
| 8 | GitHub Actions successful workflow | `16_github_actions_success.png`, `16b_github_actions_runs.png` | ✅ captured (run #1, 3/3 green) |
| 9 | Docker image build | `08_docker_build.png` | ⏳ pending, needs Docker Desktop |
| 10 | Docker container running (healthy) | `09_docker_container_running.png` | ⏳ pending |
| 11 | FastAPI Swagger UI | `10_fastapi_swagger.png` | ⏳ pending |
| 12 | Successful prediction request | `11_successful_prediction.png` | ⏳ pending (log of local uvicorn run: `evidence/local_api_demo.txt`) |
| 13 | Kubernetes deployment | `12_kubernetes_deployment.png` | ⏳ pending |
| 14 | Kubernetes service | `13_kubernetes_service.png` | ⏳ pending |
| 15 | Prometheus metrics | `14_prometheus_metrics.png` | ⏳ pending |
| 16 | Grafana dashboard | `15_grafana_dashboard.png` | ⏳ pending |

Also in `evidence/`: `clean_env_reproducibility.log` (fresh-venv install → lint → tests → train → predict) and `ruff_output.txt`.
