<#
  Windows PowerShell equivalents of the Makefile targets.
  Usage (from the repo root, with the venv activated):
      .\scripts\tasks.ps1 data
      .\scripts\tasks.ps1 train
  If scripts are blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#>
param([Parameter(Mandatory = $true)][string]$Task)
$ErrorActionPreference = "Stop"
$Image = "heart-disease-api:1.0.0"

switch ($Task) {
  "install"      { python -m pip install -r requirements.txt }
  "data"         { python -m src.data.download_data; python -m src.data.preprocessing }
  "eda"          { python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb }
  "train"        { python -m src.models.train }
  "test"         { python -m pytest -v --cov=src --cov-report=term-missing }
  "lint"         { ruff check src tests; ruff format --check src tests }
  "api"          { uvicorn src.api.main:app --host 0.0.0.0 --port 8000 }
  "mlflow"       { mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000 }
  "docker-build" { docker build -t $Image . }
  "docker-run"   { docker run --rm -d --name heart-api -p 8000:8000 $Image }
  "compose-up"   { docker compose up -d --build }
  "compose-down" { docker compose down }
  "k8s-deploy"   { kubectl apply -f deployment/kubernetes/; kubectl -n heart-disease rollout status deployment/heart-disease-api --timeout=120s }
  "k8s-status"   { kubectl -n heart-disease get deploy,pods,svc -o wide }
  "k8s-delete"   { kubectl delete -f deployment/kubernetes/ }
  "smoke"        { & "$PSScriptRoot\smoke_test.ps1" }
  default        { Write-Error "Unknown task '$Task'" }
}
