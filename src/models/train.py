"""Train, tune, compare and package heart-disease classifiers with MLflow tracking.

Workflow (each step is logged to MLflow):

1. Load the cleaned dataset (creating it from ``data/raw`` if needed).
2. Stratified 80/20 train/test split with a fixed seed. The test split is
   touched only for final reporting - never for tuning or model selection.
3. **Baseline** run per model: default hyper-parameters, 5-fold stratified CV
   on the training split, then fit on the full training split and score the
   test split.
4. **Tuning** run per model: ``GridSearchCV`` (5-fold). The refit rule is the
   same policy as step 5 (best CV ROC-AUC; near-ties broken by CV recall).
   Each grid candidate is logged as a nested child run with its mean CV metrics.
5. **Selection**: the tuned model with the best mean CV ROC-AUC wins; models
   within 0.01 AUC of the best are treated as tied and the one with higher CV
   recall is preferred (missing a diseased patient is the costlier error).
6. **Packaging**: the full ``Pipeline`` (preprocessing + model) is saved with
   joblib to ``artifacts/model.joblib``, with metadata JSON, and logged and
   registered in MLflow as ``heart-disease-classifier``.

Usage::

    python -m src.models.train            # full grids
    python -m src.models.train --quick    # tiny grids, used by CI
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from xgboost import XGBClassifier  # noqa: E402

from src.config import (  # noqa: E402
    CV_FOLDS,
    FEATURES,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PROCESSED_FILE,
    RANDOM_STATE,
    REGISTERED_MODEL_NAME,
    REPORTS_DIR,
    TARGET_LABELS,
    TEST_SIZE,
)
from src.data.preprocessing import load_processed, to_model_frame  # noqa: E402
from src.data.preprocessing import run as build_processed
from src.features.build_features import build_pipeline  # noqa: E402
from src.models.evaluate import (  # noqa: E402
    METRIC_NAMES,
    evaluate_model,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_curve,
    plot_roc_overlay,
)
from src.tracking.mlflow_tracking import (  # noqa: E402
    log_figures,
    log_metrics_prefixed,
    log_sklearn_model,
    setup_mlflow,
)

logger = logging.getLogger(__name__)

MODEL_VERSION = "1.0.0"
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
}
TIE_TOLERANCE = 0.01


def refit_auc_then_recall(cv_results: dict) -> int:
    """GridSearchCV ``refit`` rule: the same policy used to pick the final model.

    Candidates whose mean CV ROC-AUC is within ``TIE_TOLERANCE`` of the best are
    treated as equivalent (differences that small are noise on ~48-row folds);
    among them the highest mean CV recall wins, then the higher AUC.
    """
    auc = np.asarray(cv_results["mean_test_roc_auc"])
    recall = np.asarray(cv_results["mean_test_recall"])
    shortlist = np.flatnonzero(auc >= auc.max() - TIE_TOLERANCE)
    return int(max(shortlist, key=lambda i: (recall[i], auc[i])))


@dataclass
class ModelSpec:
    """A model family: display name, estimator factory and tuning grids."""

    name: str
    make: callable
    grid: dict[str, list]
    quick_grid: dict[str, list] = field(default_factory=dict)


def model_specs() -> list[ModelSpec]:
    """The three model families compared in this project."""
    return [
        ModelSpec(
            name="logistic_regression",
            make=lambda: LogisticRegression(
                solver="liblinear", max_iter=1000, random_state=RANDOM_STATE
            ),
            grid={
                "model__C": [0.01, 0.1, 1.0, 10.0],
                "model__l1_ratio": [0.0, 1.0],  # 0 = L2 (ridge), 1 = L1 (lasso)
                "model__class_weight": [None, "balanced"],
            },
            quick_grid={"model__C": [0.1, 1.0]},
        ),
        ModelSpec(
            name="random_forest",
            make=lambda: RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            grid={
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 4, 6],
                "model__min_samples_leaf": [1, 3, 5],
                "model__max_features": ["sqrt", 0.5],
            },
            quick_grid={"model__n_estimators": [50], "model__max_depth": [4, None]},
        ),
        ModelSpec(
            name="xgboost",
            make=lambda: XGBClassifier(
                random_state=RANDOM_STATE,
                eval_metric="logloss",
                n_jobs=2,
                tree_method="hist",
            ),
            grid={
                "model__n_estimators": [100, 300],
                "model__max_depth": [2, 3, 4],
                "model__learning_rate": [0.03, 0.1],
                "model__subsample": [0.8, 1.0],
            },
            quick_grid={"model__n_estimators": [50], "model__max_depth": [2, 3]},
        ),
    ]


def git_commit() -> str:
    """Current git commit hash, or 'unknown' outside a repository."""
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return ``X, y`` from the processed CSV, building it from raw if missing."""
    if not PROCESSED_FILE.exists():
        logger.info("Processed file missing - building it from data/raw")
        build_processed()
    return to_model_frame(load_processed())


def split(X, y):
    """Stratified, seeded train/test split."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def plot_feature_importance(pipeline, path: Path, title: str) -> Path | None:
    """Bar chart of feature importances (trees) or |coefficients| (linear)."""
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        values, xlabel = model.feature_importances_, "Importance"
    elif hasattr(model, "coef_"):
        values, xlabel = np.abs(model.coef_.ravel()), "|Coefficient| (standardised features)"
    else:
        return None
    order = np.argsort(values)[::-1][:15][::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh([names[i] for i in order], values[order], color="#4C72B0")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Transformed feature")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def cv_summary(cv_results: dict, prefix: str = "test_") -> dict[str, float]:
    """Mean and std of each metric from ``cross_validate`` output."""
    out = {}
    for metric in METRIC_NAMES:
        scores = cv_results[f"{prefix}{metric}"]
        out[f"{metric}_mean"] = float(np.mean(scores))
        out[f"{metric}_std"] = float(np.std(scores))
    return out


def log_test_artifacts(name: str, stage: str, y_test, pred, proba) -> list[Path]:
    """Create confusion matrix + ROC plots for one model and return paths."""
    out_dir = FIGURES_DIR / "models"
    pretty = name.replace("_", " ").title()
    return [
        plot_confusion_matrix(
            y_test,
            pred,
            f"{pretty} ({stage}) - confusion matrix",
            out_dir / f"cm_{stage}_{name}.png",
        ),
        plot_roc_curve(
            y_test,
            proba,
            f"{pretty} ({stage}) - ROC curve",
            out_dir / f"roc_{stage}_{name}.png",
            pretty,
        ),
    ]


def run_baseline(spec: ModelSpec, X_train, y_train, X_test, y_test, common_tags) -> dict:
    """Default-parameter model: CV on train + held-out test evaluation."""
    pipeline = build_pipeline(spec.make())
    with mlflow.start_run(run_name=f"baseline-{spec.name}") as run:
        mlflow.set_tags({**common_tags, "stage": "baseline", "model_name": spec.name})
        mlflow.log_params(
            {k: v for k, v in pipeline.named_steps["model"].get_params().items() if np.isscalar(v)}
        )
        start = time.perf_counter()
        cv = cross_validate(pipeline, X_train, y_train, cv=cv_splitter(), scoring=SCORING, n_jobs=1)
        cv_stats = cv_summary(cv)
        pipeline.fit(X_train, y_train)
        train_seconds = time.perf_counter() - start
        test_metrics, pred, proba = evaluate_model(pipeline, X_test, y_test)
        log_metrics_prefixed(cv_stats, "cv")
        log_metrics_prefixed(test_metrics, "test")
        mlflow.log_metric("train_seconds", train_seconds)
        log_figures(log_test_artifacts(spec.name, "baseline", y_test, pred, proba))
        logger.info(
            "[baseline] %-20s cv_auc=%.3f test_auc=%.3f test_recall=%.3f",
            spec.name,
            cv_stats["roc_auc_mean"],
            test_metrics["roc_auc"],
            test_metrics["recall"],
        )
        return {
            "model": spec.name,
            "stage": "baseline",
            "run_id": run.info.run_id,
            "params": {},
            "cv": cv_stats,
            "test": test_metrics,
            "pipeline": pipeline,
            "proba": proba,
        }


def run_tuning(spec: ModelSpec, X_train, y_train, X_test, y_test, common_tags, quick: bool) -> dict:
    """Grid search with nested child runs per candidate."""
    grid = spec.quick_grid if quick else spec.grid
    search = GridSearchCV(
        build_pipeline(spec.make()),
        param_grid=grid,
        scoring=SCORING,
        refit=refit_auc_then_recall,
        cv=cv_splitter(),
        n_jobs=1 if spec.name != "logistic_regression" else -1,
        return_train_score=False,
    )
    with mlflow.start_run(run_name=f"tuning-{spec.name}") as parent:
        mlflow.set_tags({**common_tags, "stage": "tuning", "model_name": spec.name})
        mlflow.log_param("search_strategy", "GridSearchCV")
        mlflow.log_param("refit_rule", "best CV ROC-AUC, ties within 0.01 -> higher CV recall")
        mlflow.log_param("n_candidates", int(np.prod([len(v) for v in grid.values()])))
        mlflow.log_dict({k: [str(x) for x in v] for k, v in grid.items()}, "param_grid.json")

        start = time.perf_counter()
        search.fit(X_train, y_train)
        tune_seconds = time.perf_counter() - start

        results = pd.DataFrame(search.cv_results_)
        for i, row in results.iterrows():
            with mlflow.start_run(run_name=f"{spec.name}-candidate-{i:02d}", nested=True):
                mlflow.set_tags({"stage": "tuning-candidate", "model_name": spec.name})
                mlflow.log_params(
                    {k.replace("model__", ""): str(v) for k, v in row["params"].items()}
                )
                mlflow.log_metrics(
                    {f"cv_{m}_mean": float(row[f"mean_test_{m}"]) for m in METRIC_NAMES}
                    | {f"cv_{m}_std": float(row[f"std_test_{m}"]) for m in METRIC_NAMES}
                )

        best_idx = search.best_index_
        cv_stats = {}
        for m in METRIC_NAMES:
            cv_stats[f"{m}_mean"] = float(results.loc[best_idx, f"mean_test_{m}"])
            cv_stats[f"{m}_std"] = float(results.loc[best_idx, f"std_test_{m}"])
        best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        pipeline = search.best_estimator_
        test_metrics, pred, proba = evaluate_model(pipeline, X_test, y_test)

        mlflow.log_params({f"best_{k}": str(v) for k, v in best_params.items()})
        log_metrics_prefixed(cv_stats, "cv")
        log_metrics_prefixed(test_metrics, "test")
        mlflow.log_metric("tune_seconds", tune_seconds)
        figs = log_test_artifacts(spec.name, "tuned", y_test, pred, proba)
        fi = plot_feature_importance(
            pipeline,
            FIGURES_DIR / "models" / f"feature_importance_{spec.name}.png",
            f"{spec.name.replace('_', ' ').title()} (tuned) - top features",
        )
        log_figures(figs + ([fi] if fi else []))
        results_csv = FIGURES_DIR / "models" / f"cv_results_{spec.name}.csv"
        results[["params", *[f"mean_test_{m}" for m in METRIC_NAMES], "rank_test_roc_auc"]].to_csv(
            results_csv, index=False
        )
        mlflow.log_artifact(str(results_csv), artifact_path="tuning")
        # Log the tuned pipeline (preprocessing + model) as an MLflow model.
        log_sklearn_model(pipeline, X_train.head(5))
        logger.info(
            "[tuned]    %-20s cv_auc=%.3f test_auc=%.3f test_recall=%.3f best=%s",
            spec.name,
            cv_stats["roc_auc_mean"],
            test_metrics["roc_auc"],
            test_metrics["recall"],
            best_params,
        )
        return {
            "model": spec.name,
            "stage": "tuned",
            "run_id": parent.info.run_id,
            "params": best_params,
            "cv": cv_stats,
            "test": test_metrics,
            "pipeline": pipeline,
            "proba": proba,
        }


def select_best(tuned: list[dict]) -> dict:
    """Pick the final model using CV metrics only (never the test set).

    Primary criterion: mean CV ROC-AUC (threshold-independent ranking quality).
    Models within ``TIE_TOLERANCE`` of the best AUC are considered equivalent and
    the one with the highest mean CV recall is chosen.
    """
    best_auc = max(r["cv"]["roc_auc_mean"] for r in tuned)
    shortlist = [r for r in tuned if r["cv"]["roc_auc_mean"] >= best_auc - TIE_TOLERANCE]
    return max(shortlist, key=lambda r: (r["cv"]["recall_mean"], r["cv"]["roc_auc_mean"]))


def comparison_table(results: list[dict]) -> pd.DataFrame:
    """Flatten results into the model comparison table."""
    rows = []
    for r in results:
        row = {"model": r["model"], "stage": r["stage"]}
        row |= {f"cv_{m}": round(r["cv"][f"{m}_mean"], 4) for m in METRIC_NAMES}
        row["cv_roc_auc_std"] = round(r["cv"]["roc_auc_std"], 4)
        row |= {f"test_{m}": round(r["test"][m], 4) for m in METRIC_NAMES}
        row["test_false_negatives"] = r["test"]["false_negatives"]
        row["test_false_positives"] = r["test"]["false_positives"]
        row["best_params"] = json.dumps(r["params"], default=str) if r["params"] else ""
        row["mlflow_run_id"] = r["run_id"]
        rows.append(row)
    return pd.DataFrame(rows)


def package_model(best: dict, X_train, n_train: int, n_test: int, git_sha: str) -> dict:
    """Save the winning pipeline + metadata with joblib."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["pipeline"], MODEL_PATH)
    metadata = {
        "model_name": best["model"],
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_sha,
        "features": FEATURES,
        "target_labels": {str(k): v for k, v in TARGET_LABELS.items()},
        "decision_threshold": 0.5,
        "best_params": {k: str(v) for k, v in best["params"].items()},
        "cv_metrics": best["cv"],
        "test_metrics": best["test"],
        "n_train": n_train,
        "n_test": n_test,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "mlflow_tuning_run_id": best["run_id"],
        "selection_rule": (
            "max mean 5-fold CV ROC-AUC; ties within 0.01 broken by higher CV recall"
        ),
        "intended_use": "Educational exercise only - not a clinical diagnostic tool.",
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2))
    logger.info("Saved final model to %s", MODEL_PATH)
    return metadata


def main(quick: bool = False) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    setup_mlflow()
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(X, y)
    logger.info(
        "Train %d rows (pos rate %.2f) | Test %d rows (pos rate %.2f)",
        len(X_train),
        y_train.mean(),
        len(X_test),
        y_test.mean(),
    )
    git_sha = git_commit()
    common_tags = {
        "git_commit": git_sha,
        "dataset": "UCI Heart Disease - processed.cleveland.data",
        "n_train": str(len(X_train)),
        "n_test": str(len(X_test)),
        "random_state": str(RANDOM_STATE),
        "quick_mode": str(quick),
    }

    results: list[dict] = []
    for spec in model_specs():
        results.append(run_baseline(spec, X_train, y_train, X_test, y_test, common_tags))
        results.append(run_tuning(spec, X_train, y_train, X_test, y_test, common_tags, quick))

    tuned = [r for r in results if r["stage"] == "tuned"]
    best = select_best(tuned)
    table = comparison_table(results)
    table["selected"] = (table["model"] == best["model"]) & (table["stage"] == "tuned")
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    tuned_table = table[table["stage"] == "tuned"].rename(
        columns={f"test_{m}": m for m in METRIC_NAMES}
    )
    plot_model_comparison(tuned_table, FIGURES_DIR / "model_comparison.png")
    plot_roc_overlay(
        {r["model"]: r["proba"] for r in tuned}, y_test, FIGURES_DIR / "roc_curves_tuned.png"
    )

    metadata = package_model(best, X_train, len(X_train), len(X_test), git_sha)

    # Final run: log and register the selected model as a first-class artifact.
    with mlflow.start_run(run_name=f"final-model-{best['model']}"):
        mlflow.set_tags({**common_tags, "stage": "final", "model_name": best["model"]})
        mlflow.log_params({k: str(v) for k, v in best["params"].items()})
        mlflow.log_param("selection_rule", metadata["selection_rule"])
        mlflow.log_param("source_tuning_run_id", best["run_id"])
        log_metrics_prefixed(best["cv"], "cv")
        log_metrics_prefixed(best["test"], "test")
        log_figures(
            [
                FIGURES_DIR / "model_comparison.png",
                FIGURES_DIR / "roc_curves_tuned.png",
                FIGURES_DIR / "models" / f"cm_tuned_{best['model']}.png",
                FIGURES_DIR / "models" / f"roc_tuned_{best['model']}.png",
            ]
        )
        mlflow.log_artifact(str(REPORTS_DIR / "model_comparison.csv"), artifact_path="reports")
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="joblib")
        mlflow.log_artifact(str(MODEL_METADATA_PATH), artifact_path="joblib")
        log_sklearn_model(
            best["pipeline"], X_train.head(5), registered_model_name=REGISTERED_MODEL_NAME
        )

    logger.info("Selected model: %s", best["model"])
    logger.info(
        "Model comparison:\n%s",
        table.drop(columns=["best_params", "mlflow_run_id"]).to_string(index=False),
    )
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and track heart-disease models")
    parser.add_argument("--quick", action="store_true", help="tiny grids for fast CI runs")
    main(quick=parser.parse_args().quick)
