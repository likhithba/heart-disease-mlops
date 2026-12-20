# Windows Runbook: run, verify and capture evidence

Everything here is done **on your Windows PC**. Commands are for **PowerShell**, run from the repo folder
`C:\Users\likhi\Downloads\MLOPS\heart-disease-mlops` unless stated otherwise.

The `📸` markers say which screenshot to save (file names match `screenshots/README.md`).
Use **Win + Shift + S** to capture and save into the `screenshots\` folder.

---

## Part A: one-time installs (about 30–45 min, mostly downloads)

### A1. Python 3.11
1. Download **Python 3.11.x (64-bit)** from https://www.python.org/downloads/windows/ (pick a 3.11 release, not 3.12 or 3.13).
2. In the installer, tick **"Add python.exe to PATH"**, then click *Install Now*.
3. Check: open a new PowerShell and run `py -3.11 --version`. It should print `Python 3.11.x`.

### A2. Git
1. Download from https://git-scm.com/download/win and install with the defaults.
2. Check: `git --version`
3. Set your identity once (use the email of your GitHub account):
   ```powershell
   git config --global user.name  "Your Name"
   git config --global user.email "you@example.com"
   ```

### A3. Docker Desktop (includes Kubernetes)
1. Check that virtualisation is on: Task Manager → Performance → CPU → "Virtualization: Enabled". If it's disabled, enable it in BIOS/UEFI.
2. Install WSL 2: open PowerShell **as Administrator** and run `wsl --install`, then **restart** the PC.
3. Download Docker Desktop from https://www.docker.com/products/docker-desktop/ and install it with **"Use WSL 2 instead of Hyper-V"** ticked. Restart if asked.
4. Start Docker Desktop and wait for "Engine running" (green) in the bottom-left corner.
5. Check: `docker version` and `docker run --rm hello-world`
6. **Enable Kubernetes:** Docker Desktop → ⚙ Settings → **Kubernetes** → tick **Enable Kubernetes** → *Apply & restart*. The first time it downloads images (5–10 min). Wait until the Kubernetes indicator is green.
7. Check: `kubectl version --client` and `kubectl get nodes`. It should list `docker-desktop   Ready`.

> Laptop with 8 GB RAM? In Docker Desktop → Settings → Resources, give it at least 4 GB.
> If `kubectl` isn't found, close and reopen PowerShell. Docker Desktop adds it to PATH.

---

## Part B: Python environment, data, training, tests

```powershell
cd C:\Users\likhi\Downloads\MLOPS\heart-disease-mlops
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1        # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt     # about 5 min
```

**B1. Data acquisition** 📸 `01_dataset_acquisition.png`
```powershell
python -m src.data.download_data      # data/raw already present, so it skips (offline-safe)
python -m src.data.download_data --from-local ..\heart+disease   # re-imports your UCI download + checksums
python -m src.data.preprocessing
Get-Content data\raw\download_manifest.json -TotalCount 10
```

**B2. EDA** 📸 `02_eda_visualizations.png`. Open the notebook (`jupyter notebook notebooks\01_exploratory_data_analysis.ipynb`) or the PNGs in `reports\figures\`. Screenshot a couple of plots (for example the correlation heatmap and target distribution).

**B3. Training** 📸 `03_model_training_output.png`, `04_model_comparison.png`
```powershell
python -m src.models.train            # about 2–4 min; creates mlflow.db + mlartifacts\
Import-Csv reports\model_comparison.csv | Format-Table model,stage,cv_roc_auc,cv_recall,test_recall,test_roc_auc,selected
```
Your numbers should match the README (the seed is fixed). Tiny differences in the last decimal are possible across OS/BLAS builds.

**B4. MLflow UI** 📸 `05_mlflow_experiments.png`, `06_mlflow_model_artifacts.png`
```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open http://localhost:5000 → experiment **heart-disease-classification**. Screenshot the runs table (add the columns `metrics.cv_roc_auc_mean`, `metrics.test_recall`). Then open the `final-model-logistic_regression` run → **Artifacts** tab → screenshot `model/`, `plots/` and `joblib/`. The **Models** tab shows the registered `heart-disease-classifier`. Press Ctrl+C to stop.

**B5. Tests and lint** 📸 `07_pytest_results.png`
```powershell
pytest -v --cov=src
ruff check src tests; ruff format --check src tests
```

---

## Part C: Docker

Make sure Docker Desktop shows "Engine running".

```powershell
docker build -t heart-disease-api:1.0.0 .          # 📸 08_docker_build.png (end of output)
docker images heart-disease-api
docker run -d --name heart-api -p 8000:8000 heart-disease-api:1.0.0
Start-Sleep 25
docker ps                                          # 📸 09_docker_container_running.png -> STATUS "(healthy)"
.\scripts\smoke_test.ps1                           # 📸 11_successful_prediction.png (valid + 422 invalid)
docker logs heart-api --tail 20                    # JSON request logs
```
Open http://localhost:8000/docs → expand **POST /predict** → *Try it out* → *Execute* 📸 `10_fastapi_swagger.png`

Stop it when done: `docker rm -f heart-api`

---

## Part D: Kubernetes (Docker Desktop)

```powershell
kubectl config use-context docker-desktop
kubectl apply -f deployment\kubernetes\
kubectl -n heart-disease rollout status deployment/heart-disease-api --timeout=180s
kubectl -n heart-disease get deploy,pods,svc -o wide    # 📸 12_kubernetes_deployment.png
kubectl -n heart-disease describe deployment heart-disease-api   # probes, limits, replicas
kubectl -n heart-disease get svc heart-disease-api      # 📸 13_kubernetes_service.png
.\scripts\smoke_test.ps1 -BaseUrl http://localhost:8080
kubectl -n heart-disease logs -l app.kubernetes.io/name=heart-disease-api --tail 5
```
Both pods should be `1/1 Running`. If the pods show `ErrImageNeverPull` or `ImagePullBackOff`, the image isn't in the local store: re-run `docker build -t heart-disease-api:1.0.0 .` and then `kubectl -n heart-disease rollout restart deployment/heart-disease-api`.

Optional self-healing demo: `kubectl -n heart-disease delete pod <one-pod-name>`, then `kubectl -n heart-disease get pods -w`. A replacement pod appears.

**Using Minikube instead:** `minikube start --driver=docker` → `minikube image load heart-disease-api:1.0.0` → `kubectl apply -f deployment\kubernetes\` → in a second terminal run `minikube tunnel`, then use the EXTERNAL-IP from `kubectl -n heart-disease get svc` with port 8080.

Clean up later: `kubectl delete -f deployment\kubernetes\`

---

## Part E: Monitoring (Prometheus + Grafana)

```powershell
Copy-Item .env.example .env
notepad .env                       # set GRAFANA_ADMIN_PASSWORD to any local password, save
docker compose up -d --build
docker compose ps                  # api, prometheus, grafana all "running"
python scripts\load_traffic.py --url http://localhost:8000 --n 300
```
* http://localhost:8000/metrics: raw metrics 📸 `14_prometheus_metrics.png` (or use the Prometheus UI below)
* http://localhost:9090 → *Status → Targets*: `heart-api-docker` is **UP**. `heart-api-k8s` is UP too if Part D is still running.
  In *Graph*, run `sum by (status_code) (rate(api_requests_total[1m]))` 📸 `14_prometheus_metrics.png`
* http://localhost:3000 → Dashboards → MLOps → **Heart Disease API** 📸 `15_grafana_dashboard.png`
  (Run `load_traffic.py` again just before the screenshot so the graphs move.)

Stop: `docker compose down`

---

## Part F: GitHub Actions

Follow `docs/GITHUB_GUIDE.md`, then 📸 `16_github_actions_success.png`.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `docker: error during connect` | Docker Desktop isn't running. Start it and wait for "Engine running" |
| Port 8000 already in use | `docker rm -f heart-api` or `docker compose down`, or use `-p 8001:8000` |
| `kubectl get nodes` hangs | Kubernetes still starting. Check the indicator in Docker Desktop, then retry |
| Grafana dashboard empty | Generate traffic (`load_traffic.py`), set the time range to "Last 15 minutes" |
| `pip install` fails on a package | Make sure the venv is **Python 3.11** (`python --version`) |
