# Reproducibility guide

## What makes runs reproducible
| Concern | How it is handled |
|---|---|
| Data version | Official UCI files committed byte-for-byte; `data/raw/download_manifest.json` stores SHA-256 (`processed.cleveland.data` = `a74b7efa…0427c8`) |
| Randomness | `RANDOM_STATE = 42` for the train/test split, `StratifiedKFold(shuffle=True)`, and every estimator |
| Preprocessing | One `ColumnTransformer` inside the saved `Pipeline`, so inference reuses the fitted training statistics |
| Environment | Python 3.11; direct deps pinned in `requirements.txt` / `requirements-serve.txt`; full lock in `requirements-lock.txt` |
| Experiment record | MLflow logs params, metrics, plots and models; `model_metadata.json` stores versions, git commit, params, metrics, selection rule |
| Serving environment | Docker image built from `requirements-serve.txt` with the same pinned versions |

## Verified (in the build environment, 20 Dec 2026)
* Two consecutive full `python -m src.models.train` runs produced **identical** metrics for all 6 rows of `model_comparison.csv`.
* Clean-environment test (`screenshots/evidence/clean_env_reproducibility.log`): fresh Python 3.11 venv →
  `pip install -r requirements.txt` → ruff (pass) → pytest (36 passed) → data → `train --quick` →
  quality gate (test ROC-AUC 0.961 > 0.80) → predict CLI. All steps OK.

## Reproduce from scratch
```bash
git clone https://github.com/likhithba/name-it-heart-disease-mlops.git && cd name-it-heart-disease-mlops
python3.11 -m venv .venv && source .venv/bin/activate        # Windows: py -3.11 -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt                              # or: pip install -r requirements-lock.txt (Linux)
python -m src.data.download_data                             # verifies/keeps committed raw data
python -m src.data.preprocessing
python -m src.models.train                                   # expect: logistic_regression selected, CV AUC 0.908
pytest -v
uvicorn src.api.main:app --port 8000
```

## Expected key numbers
Selected: Logistic Regression (`C=1.0`, L2, `class_weight=balanced`). CV ROC-AUC 0.9078 ± 0.0183, CV recall 0.8281.
Test: accuracy 0.8852, precision 0.8182, recall 0.9643, F1 0.8852, ROC-AUC 0.9589, TN 27 / FP 6 / FN 1 / TP 27.

Different operating systems or BLAS builds can change the last decimals of tree-model scores. Observed: a Windows run
(Python 3.11.9) matched the Linux run exactly for all rows except tuned XGBoost CV metrics (CV AUC 0.8960 vs 0.8946;
same best parameters, identical test metrics). The logistic regression result and the model selection were identical.

## Inference independent of the notebook
```python
from src.models.predict import load_model, predict
model = load_model("artifacts/model.joblib")      # full Pipeline: preprocessing + classifier
predict({"age": 67, "sex": 1, "cp": 4, "trestbps": 160, "chol": 286, "fbs": 0, "restecg": 2,
         "thalach": 108, "exang": 1, "oldpeak": 1.5, "slope": 2, "ca": 3, "thal": 3}, model=model)
# [{'prediction': 1, 'prediction_label': 'Heart disease', 'probability': 0.9977, 'confidence': 0.9977}]
```
The MLflow-registered copy loads the same way: `mlflow.sklearn.load_model("models:/heart-disease-classifier/1")`.
