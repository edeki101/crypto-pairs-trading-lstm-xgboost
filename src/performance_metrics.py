"""Forecast and classification metrics."""
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, precision_recall_fscore_support,
    confusion_matrix,
)
import numpy as np


def regression_metrics(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def classification_metrics(y_true, y_pred, labels=(0, 1, 2)):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), average="macro", zero_division=0
    )
    return {
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(labels)).tolist(),
    }
