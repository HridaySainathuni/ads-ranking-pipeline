"""Marginal off-policy evaluation for additive impression rewards."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Estimate:
    value: float | None
    effective_sample_size: float


def _ess(weights: np.ndarray) -> float:
    # Rescaling avoids squaring very large weights.
    maximum = weights.max(initial=0.0)
    if maximum == 0:
        return 0.0
    scaled = weights / maximum
    return float(scaled.sum() ** 2 / np.square(scaled).sum())


def importance_weights(logging: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return target/logging, excluding rows with zero logging probability."""
    logging, target = np.asarray(logging, dtype=float), np.asarray(target, dtype=float)
    if logging.shape != target.shape or logging.ndim != 1:
        raise ValueError("propensities must be aligned one-dimensional arrays")
    if not (np.isfinite(logging).all() and np.isfinite(target).all()):
        raise ValueError("propensities must be finite")
    if np.any((logging < 0) | (logging > 1) | (target < 0) | (target > 1)):
        raise ValueError("propensities must be in [0, 1]")
    return np.divide(target, logging, out=np.zeros_like(target), where=logging > 0)


def evaluate(
    reward: np.ndarray,
    logging: np.ndarray,
    target: np.ndarray,
    observed_prediction: np.ndarray,
    target_prediction: np.ndarray,
    *,
    clip: float = 10.0,
) -> dict[str, Estimate]:
    """Estimate mean reward per slot (multiply by slots for reward/request).

    target_prediction is the target-policy expectation of the reward model
    for each context/slot; observed_prediction is its prediction for the
    logged action. Rows with zero logged propensity are invalid observations
    and excluded from all denominators. Identification requires target
    support under the logging policy, which cannot be checked from chosen
    actions alone. The caller must verify this over the candidate context.
    """
    weights = importance_weights(logging, target)
    reward, observed_prediction, target_prediction = (
        np.asarray(x, dtype=float) for x in (reward, observed_prediction, target_prediction)
    )
    if any(x.shape != weights.shape or not np.isfinite(x).all()
           for x in (reward, observed_prediction, target_prediction)):
        raise ValueError("rewards and predictions must be finite and aligned")
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError("clip must be positive and finite")
    valid = np.asarray(logging) > 0
    if not valid.any():
        raise ValueError("no positive-propensity observations")
    w, y, q, v = (x[valid] for x in (weights, reward, observed_prediction, target_prediction))
    clipped = np.minimum(w, clip)
    ess = _ess(w)
    return {
        "naive": Estimate(float(y.mean()), float(y.size)),
        "ips": Estimate(float(np.mean(w * y)), ess),
        "clipped_ips": Estimate(float(np.mean(clipped * y)), _ess(clipped)),
        "snips": Estimate(float(np.average(y, weights=w)) if w.sum() else None, ess),
        "dr": Estimate(float(np.mean(v + w * (y - q))), ess),
    }
