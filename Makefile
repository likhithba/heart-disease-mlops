# Convenience targets (Linux/macOS/WSL/CI). Windows PowerShell users: see scripts/tasks.ps1
PY ?= python
IMAGE ?= heart-disease-api:1.0.0

.PHONY: install data eda train test lint format api mlflow docker-build docker-run compose-up compose-down k8s-deploy k8s-status k8s-delete all

install:        ## install all dependencies
	$(PY) -m pip install -r requirements.txt

data:           ## download official UCI data and build the processed CSV
	$(PY) -m src.data.download_data
	$(PY) -m src.data.preprocessing

eda:            ## execute the EDA notebook in place (writes figures)
	$(PY) -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploratory_data_analysis.ipynb

train:          ## train, tune, track (MLflow) and package the best model
	$(PY) -m src.models.train

test:
	$(PY) -m pytest -v --cov=src --cov-report=term-missing

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff check --fix src tests
	ruff format src tests

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

docker-build:
	docker build -t $(IMAGE) .

docker-run:
	docker run --rm -d --name heart-api -p 8000:8000 $(IMAGE)

compose-up:
	docker compose up -d --build

compose-down:
	docker compose down

k8s-deploy:
	kubectl apply -f deployment/kubernetes/
	kubectl -n heart-disease rollout status deployment/heart-disease-api --timeout=120s

k8s-status:
	kubectl -n heart-disease get deploy,pods,svc -o wide

k8s-delete:
	kubectl delete -f deployment/kubernetes/

all: install data train test lint
