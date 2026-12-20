"""Central project configuration.

All paths are resolved relative to the repository root so scripts behave the
same whether they are run from the root, from CI, or inside Docker. Values that
change between environments (tracking URI, model path, log level) can be
overridden with environment variables - nothing secret is hardcoded here.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------- data paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Official UCI source (dataset id 45, "Heart Disease", DOI 10.24432/C52P4X).
UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
UCI_LANDING_PAGE = "https://archive.ics.uci.edu/dataset/45/heart+disease"
RAW_ZIP_NAME = "heart+disease.zip"
# The 14-attribute Cleveland subset is the one used by virtually all published
# work on this dataset; the other three sites have far more missing values.
RAW_CLEVELAND_FILE = RAW_DIR / "processed.cleveland.data"
PROCESSED_FILE = PROCESSED_DIR / "heart_cleveland_clean.csv"

# ---------------------------------------------------------------- columns
# Column order exactly as documented in heart-disease.names (attributes #3, #4,
# #9, #10, #12, #16, #19, #32, #38, #40, #41, #44, #51, #58).
RAW_COLUMNS = [
    "age",  # years
    "sex",  # 1 = male, 0 = female
    "cp",  # chest pain type: 1 typical angina, 2 atypical, 3 non-anginal, 4 asymptomatic
    "trestbps",  # resting blood pressure (mm Hg)
    "chol",  # serum cholesterol (mg/dl)
    "fbs",  # fasting blood sugar > 120 mg/dl (1 = true)
    "restecg",  # resting ECG: 0 normal, 1 ST-T abnormality, 2 LV hypertrophy
    "thalach",  # maximum heart rate achieved
    "exang",  # exercise-induced angina (1 = yes)
    "oldpeak",  # ST depression induced by exercise relative to rest
    "slope",  # slope of peak exercise ST segment: 1 up, 2 flat, 3 down
    "ca",  # number of major vessels (0-3) coloured by fluoroscopy
    "thal",  # 3 normal, 6 fixed defect, 7 reversible defect
    "num",  # diagnosis: 0 = <50% narrowing, 1-4 = >50% narrowing
]
RAW_TARGET = "num"
TARGET = "target"  # binary: 1 if num > 0 (disease present), else 0
MISSING_TOKEN = "?"

NUMERIC_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL_FEATURES = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_LABELS = {0: "No heart disease", 1: "Heart disease"}

# ---------------------------------------------------------------- modelling
RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", ARTIFACTS_DIR / "model.joblib"))
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------- MLflow
MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI", f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)
MLFLOW_ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT", (PROJECT_ROOT / "mlartifacts").as_uri())
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "heart-disease-classification")
REGISTERED_MODEL_NAME = "heart-disease-classifier"
