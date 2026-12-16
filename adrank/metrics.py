"""Offline metrics for click models.

Normalized entropy (NE) is the log loss divided by the log loss of always predicting
the background CTR. NE below 1.0 means the model beats the base rate. It is the
standard offline metric for ads click models because it is less sensitive to the
base rate than raw log loss.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

EPS = 1e-7


def normalized_entropy(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1 - EPS)
    base = np.clip(y.mean(), EPS, 1 - EPS)
    baseline = -(base * np.log(base) + (1 - base) * np.log(1 - base))
    return float(log_loss(y, p, labels=[0, 1]) / baseline)


def calibration_ratio(y: np.ndarray, p: np.ndarray) -> float:
    """Predicted clicks over observed clicks. 1.0 means well calibrated in aggregate."""
    return float(p.sum() / max(y.sum(), 1))


def summarize(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, np.clip(p, EPS, 1 - EPS), labels=[0, 1])),
        "normalized_entropy": normalized_entropy(y, p),
        "calibration_ratio": calibration_ratio(y, p),
    }
