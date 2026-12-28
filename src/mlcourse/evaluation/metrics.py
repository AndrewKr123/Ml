"""Единый набор метрик для классических моделей и нейросетей."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def binary_classification_metrics(
    y_true, y_pred, y_prob=None
) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    return metrics


def multiclass_classification_metrics(
    y_true, y_pred, y_prob=None
) -> dict[str, float | None]:
    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if y_prob is not None:
        try:
            metrics["roc_auc_ovr"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
        except ValueError:
            metrics["roc_auc_ovr"] = None
    return metrics


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "rmsle": float(
            np.sqrt(
                mean_squared_error(
                    np.log1p(np.maximum(y_true, 0)),
                    np.log1p(np.maximum(y_pred, 0)),
                )
            )
        ),
        "r2": float(r2_score(y_true, y_pred)),
    }


def print_metrics(title: str, metrics: dict[str, float | None]) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    for name, value in metrics.items():
        value_text = "—" if value is None else f"{value:,.4f}"
        print(f"{name:>16}: {value_text}")
