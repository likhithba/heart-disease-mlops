# Evidence checklist

Screenshots must come from real runs on your machine (see `docs/WINDOWS_RUNBOOK.md`; the 📸 markers there name each file).
`evidence/` already holds **genuine text logs** captured from runs in the build environment on 20 Dec 2026.

| # | Evidence | File | Status |
|---|---|---|---|
| 1 | Dataset acquisition | `01_dataset_acquisition.png` | ✅ captured |
| 2 | EDA visualizations | `02_eda_visualizations.png` | ✅ captured |
| 3 | Model training output | `03_model_training_output.png` | ✅ captured |
| 4 | Model comparison | `04_model_comparison.png` | ✅ captured |
| 5 | MLflow experiment dashboard | `05_mlflow_experiments.png` | ✅ captured (83 runs) |
| 6 | MLflow model artifacts | `06_mlflow_model_artifacts.png` | ✅ captured |
| 7 | Pytest results | `07_pytest_results.png` | ✅ captured (36 passed, ruff clean) |
| 8 | GitHub Actions successful workflow | `16_github_actions_success.png`, `16b_github_actions_runs.png`, `16c_github_actions_failure.png` (deliberate failure) | ✅ captured |
| 9 | Docker image build | `08_docker_build.png` | ✅ captured |
| 10 | Docker container running | `09_docker_container_running.png`, `09b_api_root.png` | ✅ captured |
| 11 | FastAPI Swagger UI | `10_fastapi_swagger.png`, `10b_swagger_curl.png`, `10c_swagger_response.png` | ✅ captured |
| 12 | Successful prediction request | `11_successful_prediction.png`, `11b_invalid_input_and_metrics.png`, `11c_container_logs.png` | ✅ captured |
| 13 | Kubernetes deployment | `12_kubernetes_deployment.png`, `12a_k8s_enable_kubeadm.png`, `12a2_k8s_cluster_running.png`, `12b_kubernetes_describe.png`, `12c_kubernetes_describe_events.png` | ✅ captured |
| 14 | Kubernetes service | `13_kubernetes_service.png` (NodePort smoke test), `13a_kubernetes_logs.png`, `13c_kubernetes_loadbalancer_svc.png` (LoadBalancer; smoke test log in `evidence/k8s_loadbalancer_smoke_test.txt`) | ✅ captured |
| 15 | Prometheus metrics | `14_prometheus_metrics.png`, `14a_compose_stack_up.png` | ✅ captured |
| 16 | Grafana dashboard | `15_grafana_dashboard.png`, `15b_load_traffic_and_teardown.png` | ✅ captured |

Also in `evidence/`: `clean_env_reproducibility.log` (fresh-venv install → lint → tests → train → predict) and `ruff_output.txt`.
