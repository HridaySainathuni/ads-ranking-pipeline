import json
import math

import numpy as np
import pytest

from adrank.drift import (
    DriftThresholds,
    calibration_summary,
    expected_calibration_error,
    ks_statistic,
    monitor_day,
    population_stability_index,
    psi_from_proportions,
    simulate_drift_scenario,
)


def test_psi_exact_values():
    # Identical shares: every term is (a - e) * log(a / e) = 0.
    assert psi_from_proportions([0.5, 0.5], [0.5, 0.5]) == 0.0
    # Hand-computed: (-0.25) * log(0.5) + 0.25 * log(1.5).
    expected = -0.25 * math.log(0.5) + 0.25 * math.log(1.5)
    assert psi_from_proportions([0.5, 0.5], [0.25, 0.75]) == pytest.approx(expected, rel=1e-12)
    assert psi_from_proportions([0.5, 0.5], [0.25, 0.75]) == pytest.approx(0.2746530721670274, rel=1e-12)
    # Counts normalize to the same proportions.
    assert psi_from_proportions([50, 50], [25, 75]) == pytest.approx(expected, rel=1e-12)
    # Three bins, also hand-computed term by term.
    expected3 = (0.2 - 0.1) * math.log(2.0) + (0.3 - 0.3) * math.log(1.0) + (0.5 - 0.6) * math.log(0.5 / 0.6)
    assert psi_from_proportions([0.1, 0.3, 0.6], [0.2, 0.3, 0.5]) == pytest.approx(expected3, rel=1e-12)


def test_psi_empty_bin_is_large_but_finite():
    # A bin that empties out entirely must not produce inf or nan.
    psi = psi_from_proportions([0.5, 0.5], [1.0, 0.0])
    assert math.isfinite(psi)
    assert psi > 1.0


def test_psi_on_samples_identical_and_shifted():
    rng = np.random.default_rng(0)
    reference = rng.normal(0, 1, size=20_000)
    same = rng.normal(0, 1, size=20_000)
    shifted = rng.normal(1.0, 1, size=20_000)
    assert population_stability_index(reference, reference) == 0.0
    assert population_stability_index(reference, same) < 0.01
    # A one-sigma mean shift is far past the 0.25 alert rule of thumb.
    assert population_stability_index(reference, shifted) > 0.25


def test_psi_binary_feature_share_shift():
    reference = np.array([0.0] * 500 + [1.0] * 500)
    current = np.array([0.0] * 250 + [1.0] * 750)
    # One bin per value, so this is the exact two-bin PSI above.
    assert population_stability_index(reference, current) == pytest.approx(0.2746530721670274, rel=1e-12)


def test_ks_exact_values():
    assert ks_statistic([0, 1, 2, 3], [0, 1, 2, 3]) == 0.0
    # CDFs differ by one of four points everywhere in the overlap.
    assert ks_statistic([0, 1, 2, 3], [1, 2, 3, 4]) == 0.25
    assert ks_statistic([0, 0, 0], [1, 1, 1]) == 1.0
    # Binary feature: D is exactly the share shift.
    reference = np.array([0.0] * 500 + [1.0] * 500)
    current = np.array([0.0] * 280 + [1.0] * 720)
    assert ks_statistic(reference, current) == pytest.approx(0.22)


def test_ece_exact_value():
    # Bins of width 0.1: each point sits alone, so ECE is the mean gap.
    y = [0, 1, 1, 0]
    p = [0.1, 0.9, 0.8, 0.2]
    assert expected_calibration_error(y, p) == pytest.approx((0.1 + 0.1 + 0.2 + 0.2) / 4)
    # Perfectly calibrated in aggregate and per bin.
    assert expected_calibration_error([0, 1], [0.5, 0.5]) == 0.0
    # p = 1.0 lands in the last bin, not past it.
    assert expected_calibration_error([1], [1.0]) == 0.0


def test_calibration_summary_ratio_and_status():
    summary = calibration_summary([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5])
    assert summary["calibration_ratio"] == 1.0
    assert summary["status"] == "ok"
    # Predicted clicks double the observed: past the 1.25 alert band.
    over = calibration_summary([1, 0, 0, 0], [0.5, 0.5, 0.5, 0.5])
    assert over["calibration_ratio"] == 2.0
    assert over["status"] == "alert"
    # No clicks: ratio is None (JSON-safe), ECE still reports the gap.
    none = calibration_summary([0, 0], [0.1, 0.1])
    assert none["calibration_ratio"] is None
    assert none["ece"] == pytest.approx(0.1)
    json.dumps(none)


def test_monitor_day_detects_drifted_day_and_localizes_segment():
    scenario = simulate_drift_scenario(n_per_day=20_000, seed=7)
    reports = {
        day["day"]: monitor_day(
            scenario["reference_features"], day["features"], day["y"], day["p"], day["segments"]
        )
        for day in scenario["days"]
    }
    drifted = reports[scenario["drifted_day"]]
    assert drifted["overall_status"] == "alert"
    alert_scopes = {a["scope"] for a in drifted["alerts"] if a["status"] == "alert"}
    assert {"feature:log_bid", "feature:user_ctr_7d", "feature:is_android"} <= alert_scopes
    assert "calibration:device=android" in alert_scopes
    # The control feature did not move, and iOS stayed calibrated, so the
    # report localizes the problem instead of alerting on everything.
    assert drifted["features"]["ad_ctr_7d"]["status"] == "ok"
    assert drifted["calibration"]["segments"]["device"]["ios"]["status"] == "ok"
    android = drifted["calibration"]["segments"]["device"]["android"]
    assert android["calibration_ratio"] > 1.25
    json.dumps(drifted)

    # Stable days never alert. A warn from segment noise is allowed.
    for day, report in reports.items():
        if day != scenario["drifted_day"]:
            assert report["overall_status"] != "alert"
            assert max(f["psi"] for f in report["features"].values()) < 0.01


def test_monitor_day_stable_fixture_is_quiet():
    rng = np.random.default_rng(3)
    n = 20_000
    reference = {"log_bid": rng.normal(-0.2, 0.6, size=7 * n), "is_android": (rng.random(7 * n) < 0.5).astype(float)}
    current = {"log_bid": rng.normal(-0.2, 0.6, size=n), "is_android": (rng.random(n) < 0.5).astype(float)}
    p = np.full(n, 0.04)
    y = (rng.random(n) < 0.04).astype(float)
    report = monitor_day(reference, current, y, p, {"device": np.where(current["is_android"] == 1, "android", "ios")})
    assert report["overall_status"] == "ok"
    assert report["alerts"] == []


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        psi_from_proportions([0.5, 0.5], [0.5])
    with pytest.raises(ValueError):
        population_stability_index([], [1.0])
    with pytest.raises(ValueError):
        population_stability_index([0.0, np.nan], [0.0, 1.0])
    with pytest.raises(ValueError):
        expected_calibration_error([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], [0.1, 1.2])
    with pytest.raises(ValueError):
        monitor_day({"a": [1.0, 2.0]}, {"b": [1.0, 2.0]}, [0, 1], [0.1, 0.2])
    with pytest.raises(ValueError):
        monitor_day({"a": [1.0, 2.0]}, {"a": [1.0, 2.0]}, [0, 1], [0.1, 0.2], {"device": ["ios"]})
    with pytest.raises(ValueError):
        DriftThresholds(psi_warn=0.3, psi_alert=0.25)
    with pytest.raises(ValueError):
        simulate_drift_scenario(drifted_day=7)
