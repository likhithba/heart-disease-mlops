"""Pydantic request/response models for the prediction API.

Validation mirrors the documented UCI attribute domains so that impossible or
out-of-domain inputs are rejected with HTTP 422 *before* they reach the model.
Unknown fields are rejected too (``extra="forbid"``) to catch typos such as
``"cholesterol"`` instead of ``"chol"``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE_PATIENT = {
    "age": 63,
    "sex": 1,
    "cp": 1,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 2,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 3,
    "ca": 0,
    "thal": 6,
}


class PatientFeatures(BaseModel):
    """The 13 Cleveland input attributes, with documented value domains."""

    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [EXAMPLE_PATIENT]})

    age: int = Field(..., ge=1, le=120, description="Age in years")
    sex: Literal[0, 1] = Field(..., description="1 = male, 0 = female")
    cp: Literal[1, 2, 3, 4] = Field(
        ..., description="Chest pain: 1 typical angina, 2 atypical, 3 non-anginal, 4 asymptomatic"
    )
    trestbps: float = Field(..., ge=50, le=250, description="Resting blood pressure (mm Hg)")
    chol: float = Field(..., ge=50, le=700, description="Serum cholesterol (mg/dl)")
    fbs: Literal[0, 1] = Field(..., description="Fasting blood sugar > 120 mg/dl (1 = true)")
    restecg: Literal[0, 1, 2] = Field(
        ..., description="Resting ECG: 0 normal, 1 ST-T abnormality, 2 LV hypertrophy"
    )
    thalach: float = Field(..., ge=50, le=250, description="Maximum heart rate achieved")
    exang: Literal[0, 1] = Field(..., description="Exercise-induced angina (1 = yes)")
    oldpeak: float = Field(..., ge=0, le=10, description="ST depression induced by exercise")
    slope: Literal[1, 2, 3] = Field(..., description="Peak exercise ST slope: 1 up, 2 flat, 3 down")
    ca: int = Field(..., ge=0, le=3, description="Major vessels coloured by fluoroscopy (0-3)")
    thal: Literal[3, 6, 7] = Field(
        ..., description="Thalassemia: 3 normal, 6 fixed defect, 7 reversible defect"
    )


class PredictionResponse(BaseModel):
    """Structured prediction output."""

    prediction: int = Field(..., description="1 = heart disease (num > 0), 0 = no heart disease")
    prediction_label: str
    probability: float = Field(..., description="Model probability of class 1 (heart disease)")
    confidence: float = Field(..., description="Probability of the predicted class")
    model_name: str
    model_version: str
    disclaimer: str = (
        "Educational model trained on the UCI Cleveland dataset; not a medical diagnosis."
    )


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
