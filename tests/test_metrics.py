import numpy as np

from adrank.metrics import calibration_ratio, normalized_entropy, summarize


def test_base_rate_has_normalized_entropy_of_one():
    y = np.array([0] * 90 + [1] * 10)
    assert abs(normalized_entropy(y, np.full(100, 0.1)) - 1.0) < 1e-6


def test_better_predictions_lower_normalized_entropy():
    y = np.array([0] * 90 + [1] * 10)
    good = np.where(y == 1, 0.6, 0.05)
    assert normalized_entropy(y, good) < 1.0
    assert summarize(y, good)["auc"] == 1.0


def test_calibration_ratio():
    y = np.array([0, 1, 0, 1])
    assert calibration_ratio(y, np.full(4, 0.5)) == 1.0
