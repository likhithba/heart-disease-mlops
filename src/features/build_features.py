"""Feature engineering: the shared preprocessing ``ColumnTransformer``.

The same transformer object is embedded inside every model ``Pipeline`` and
saved with the trained model, so inference applies *exactly* the training-time
preprocessing (same imputation statistics, same category vocabulary, same
scaling parameters).

Choices:

* Numeric features -> median imputation (robust to the skewed ``chol`` and
  ``oldpeak`` distributions) followed by standard scaling. Scaling matters for
  Logistic Regression (regularisation strength is scale-dependent); tree models
  are unaffected by it, so keeping one shared transformer is harmless.
* Categorical features -> most-frequent imputation followed by one-hot
  encoding. The codes (e.g. chest-pain type 1-4, thal 3/6/7) are nominal labels,
  not quantities, so treating them as numbers would impose a false ordering.
  ``handle_unknown="ignore"`` keeps the API from crashing on an unseen code
  (the API schema already rejects out-of-domain values; this is defence in depth).
* ``ca`` (0-3 vessels) is a count, so it is kept numeric.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted preprocessing transformer for the 13 input features."""
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, NUMERIC_FEATURES),
            ("cat", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_pipeline(estimator) -> Pipeline:
    """Wrap ``estimator`` with the preprocessing step into one ``Pipeline``."""
    return Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", estimator)])
