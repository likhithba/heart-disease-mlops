"""Evaluation helpers: metrics and plots shared by training and reporting."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend for CI / Docker

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import TARGET_LABELS  # noqa: E402

METRIC_NAMES = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def compute_metrics(y_true, y_pred, y_proba) -> dict[str, float]:
    """Return the five headline classification metrics plus FN/FP counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def evaluate_model(model, X, y) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Predict on ``X`` and return (metrics, predictions, positive-class probabilities)."""
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return compute_metrics(y, pred, proba), pred, proba


def plot_confusion_matrix(y_true, y_pred, title: str, path: Path) -> Path:
    """Save a labelled confusion-matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(
        confusion_matrix(y_true, y_pred, labels=[0, 1]),
        display_labels=[TARGET_LABELS[0], TARGET_LABELS[1]],
    ).plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc_curve(y_true, y_proba, title: str, path: Path, label: str = "model") -> Path:
    """Save a ROC curve with AUC in the legend and a chance diagonal."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    RocCurveDisplay.from_predictions(y_true, y_proba, name=label, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance (AUC = 0.50)")
    ax.set_title(title)
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_roc_overlay(curves: dict[str, tuple[np.ndarray, np.ndarray]], y_true, path: Path) -> Path:
    """Overlay ROC curves for several models: ``curves[name] = (y_true, proba)``."""
    fig, ax = plt.subplots(figsize=(6, 5.5))
    for name, proba in curves.items():
        RocCurveDisplay.from_predictions(y_true, proba, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance (AUC = 0.50)")
    ax.set_title("ROC curves on held-out test set (tuned models)")
    ax.set_xlabel("False positive rate (1 - specificity)")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_model_comparison(table: pd.DataFrame, path: Path) -> Path:
    """Grouped bar chart of test metrics per model (rows = models)."""
    data = table.set_index("model")[METRIC_NAMES]
    fig, ax = plt.subplots(figsize=(9, 5))
    data.plot(kind="bar", ax=ax, width=0.8, colormap="tab10", edgecolor="black", linewidth=0.4)
    ax.set_title("Model comparison on held-out test set")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.18)
    ax.legend(title="Metric", loc="upper center", ncol=5, fontsize=8, frameon=True)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
