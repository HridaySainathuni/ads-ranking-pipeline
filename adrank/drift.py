"""Drift and calibration monitoring for the ranking model.

A model can get worse without any code changing: the traffic mix shifts,
a feature pipeline starts writing different values, or users stop clicking
the way they used to. Offline AUC on last week's data says nothing about
any of that. This module compares each new day against a reference window
(the days the model was trained and calibrated on) on two axes:

- Feature drift, per feature: the population stability index (PSI) and the
  two-sample Kolmogorov-Smirnov statistic (KS). PSI bins the reference
  distribution and sums (actual - expected) * log(actual / expected) over
  bins. It is the standard scorecard-monitoring statistic, and its usual
  rules of thumb are PSI under 0.1 for no meaningful shift, 0.1 to 0.25
  for a moderate shift, and over 0.25 for a large one. KS is the largest
  gap between the two empirical CDFs. It needs no binning, so it catches
  shifts that fall inside PSI bins, while PSI says how much mass moved.
- Calibration drift: predicted clicks over observed clicks (the ratio in
  adrank/metrics.py) and expected calibration error (ECE), overall and by
  segment. Auction prices depend on predicted CTR directly, so a model
  that overpredicts by 30% on one device is mispricing that device even if
  its ranking, and therefore its AUC, is unchanged. Segment cuts matter
  because an overall ratio near 1.0 can hide one segment overpredicting
  and another underpredicting.

Thresholds are alert heuristics, not significance tests. PSI and KS both
grow with sample size for a fixed underlying shift, and ECE is noisy in
small segments, so the defaults here are tuned for days with tens of
thousands of impressions and should be revisited at a different scale.
bench/drift_monitoring.py simulates a stable week, then a drifted day
(traffic mix, bids, and historical CTR features shift, and Android users
stop clicking at the rate the model expects), and checks that the monitor
stays quiet on stable days and alerts on the drifted one. All of that data
is simulated, like the rest of this project.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

STATUS_ORDER = {"ok": 0, "warn": 1, "alert": 2}


@dataclass(frozen=True)
class DriftThresholds:
    """Warn and alert cutoffs. See the module docstring for the PSI rules."""

    psi_warn: float = 0.10
    psi_alert: float = 0.25
    ks_warn: float = 0.05
    ks_alert: float = 0.10
    ece_warn: float = 0.01
    ece_alert: float = 0.02
    # Calibration ratio bands, roughly symmetric on a log scale: warn
    # outside 0.90 to 1.10, alert outside 0.80 to 1.25.
    ratio_warn_low: float = 0.90
    ratio_warn_high: float = 1.10
    ratio_alert_low: float = 0.80
    ratio_alert_high: float = 1.25

    def __post_init__(self) -> None:
        for name in ("psi", "ks", "ece"):
            warn, alert = getattr(self, f"{name}_warn"), getattr(self, f"{name}_alert")
            if not 0 <= warn < alert:
                raise ValueError(f"{name} thresholds must satisfy 0 <= warn < alert")
        if not 0 < self.ratio_alert_low < self.ratio_warn_low <= 1.0:
            raise ValueError("ratio low thresholds must satisfy 0 < alert < warn <= 1")
        if not 1.0 <= self.ratio_warn_high < self.ratio_alert_high:
            raise ValueError("ratio high thresholds must satisfy 1 <= warn < alert")


DEFAULT_THRESHOLDS = DriftThresholds()


def _status(value: float, warn: float, alert: float) -> str:
    if value >= alert:
        return "alert"
    if value >= warn:
        return "warn"
    return "ok"


def _ratio_status(ratio: float | None, thresholds: DriftThresholds) -> str:
    if ratio is None:
        return "ok"
    if ratio <= thresholds.ratio_alert_low or ratio >= thresholds.ratio_alert_high:
        return "alert"
    if ratio <= thresholds.ratio_warn_low or ratio >= thresholds.ratio_warn_high:
        return "warn"
    return "ok"


def _worst(*statuses: str) -> str:
    return max(statuses, key=STATUS_ORDER.__getitem__)


def _as_finite_1d(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float).ravel()
    if len(arr) == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def psi_from_proportions(expected, actual, eps: float = 1e-4) -> float:
    """PSI from bin proportions: sum((actual - expected) * log(actual / expected)).

    Proportions are normalized, then floored at eps so an empty bin gives a
    large but finite contribution instead of infinity. With no empty bins
    the value is exact, which the tests check against hand-computed cases.
    """
    if eps <= 0:
        raise ValueError("eps must be positive")
    expected = np.asarray(expected, dtype=float).ravel()
    actual = np.asarray(actual, dtype=float).ravel()
    if expected.shape != actual.shape or len(expected) == 0:
        raise ValueError("expected and actual must be non-empty and the same length")
    if np.any(expected < 0) or np.any(actual < 0):
        raise ValueError("proportions must not be negative")
    if expected.sum() <= 0 or actual.sum() <= 0:
        raise ValueError("proportions must have positive total")
    expected = np.maximum(expected / expected.sum(), eps)
    actual = np.maximum(actual / actual.sum(), eps)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _bin_proportions(reference: np.ndarray, current: np.ndarray, n_bins: int):
    """Bin shares for reference and current on shared bins.

    Features with few distinct reference values (is_android, slot) get one
    bin per value, including values that only appear in the current day, so
    a share shift in a binary feature is visible. Continuous features get
    quantile bins from the reference, so each reference bin holds about
    1 / n_bins of the reference mass by construction.
    """
    reference_values = np.unique(reference)
    if len(reference_values) <= n_bins:
        values = np.union1d(reference_values, np.unique(current))
        expected = np.array([np.mean(reference == v) for v in values])
        actual = np.array([np.mean(current == v) for v in values])
        return expected, actual
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, n_bins + 1)))
    interior = edges[1:-1]
    expected = np.bincount(np.searchsorted(interior, reference, side="right"), minlength=len(edges) - 1)
    actual = np.bincount(np.searchsorted(interior, current, side="right"), minlength=len(edges) - 1)
    return expected / len(reference), actual / len(current)


def population_stability_index(reference, current, n_bins: int = 10) -> float:
    """PSI of current against reference. 0 means identical bin shares."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2")
    reference = _as_finite_1d(reference, "reference")
    current = _as_finite_1d(current, "current")
    expected, actual = _bin_proportions(reference, current, n_bins)
    return psi_from_proportions(expected, actual)


def ks_statistic(reference, current) -> float:
    """Two-sample Kolmogorov-Smirnov D: the largest empirical CDF gap."""
    reference = np.sort(_as_finite_1d(reference, "reference"))
    current = np.sort(_as_finite_1d(current, "current"))
    points = np.union1d(reference, current)
    cdf_reference = np.searchsorted(reference, points, side="right") / len(reference)
    cdf_current = np.searchsorted(current, points, side="right") / len(current)
    return float(np.max(np.abs(cdf_reference - cdf_current)))


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    """ECE over equal-width predicted-probability bins.

    Each bin contributes its share of impressions times the gap between its
    mean prediction and its observed click rate. Equal-width bins keep the
    definition simple and exact on small fixtures. With CTRs near 3%, most
    impressions land in the first bin, so ECE here mostly tracks the
    aggregate gap and the calibration ratio carries the relative signal.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    y = _as_finite_1d(y, "y")
    p = _as_finite_1d(p, "p")
    if len(y) != len(p):
        raise ValueError("y and p must be the same length")
    if np.any((y != 0) & (y != 1)):
        raise ValueError("y must contain only 0 and 1")
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p must contain probabilities between 0 and 1")
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def calibration_summary(y, p, thresholds: DriftThresholds = DEFAULT_THRESHOLDS) -> dict:
    """Calibration ratio and ECE for one slice, with a warn/alert status."""
    y = _as_finite_1d(y, "y")
    p = _as_finite_1d(p, "p")
    clicks = float(y.sum())
    # With no observed clicks the ratio is undefined, not infinite. ECE
    # still reports the absolute gap, and the report stays JSON-safe.
    ratio = float(p.sum() / clicks) if clicks > 0 else None
    ece = expected_calibration_error(y, p)
    return {
        "n": int(len(y)),
        "clicks": int(clicks),
        "observed_ctr": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "calibration_ratio": ratio,
        "ece": ece,
        "status": _worst(_ratio_status(ratio, thresholds), _status(ece, thresholds.ece_warn, thresholds.ece_alert)),
    }


def feature_drift(reference: dict, current: dict, thresholds: DriftThresholds = DEFAULT_THRESHOLDS) -> dict:
    """PSI and KS per feature. Reference and current must carry the same features."""
    if set(reference) != set(current):
        raise ValueError(f"feature mismatch: reference {sorted(reference)} vs current {sorted(current)}")
    out = {}
    for name in sorted(reference):
        ref = _as_finite_1d(reference[name], f"reference[{name}]")
        cur = _as_finite_1d(current[name], f"current[{name}]")
        psi = population_stability_index(ref, cur)
        ks = ks_statistic(ref, cur)
        out[name] = {
            "psi": psi,
            "ks": ks,
            "reference_mean": float(ref.mean()),
            "current_mean": float(cur.mean()),
            "status": _worst(
                _status(psi, thresholds.psi_warn, thresholds.psi_alert),
                _status(ks, thresholds.ks_warn, thresholds.ks_alert),
            ),
        }
    return out


def monitor_day(
    reference_features: dict,
    current_features: dict,
    y,
    p,
    segments: dict | None = None,
    thresholds: DriftThresholds = DEFAULT_THRESHOLDS,
) -> dict:
    """One day's drift report against the reference window, as plain JSON types.

    segments maps a segment name (device, slot) to one label per impression.
    The alerts list holds every warn or alert, worst first, so a caller can
    page on alert and log warn without re-deriving statuses.
    """
    y = _as_finite_1d(y, "y")
    p = _as_finite_1d(p, "p")
    if len(y) != len(p):
        raise ValueError("y and p must be the same length")
    features = feature_drift(reference_features, current_features, thresholds)
    calibration = {"overall": calibration_summary(y, p, thresholds), "segments": {}}
    for segment_name, labels in (segments or {}).items():
        labels = np.asarray(labels).ravel()
        if len(labels) != len(y):
            raise ValueError(f"segment {segment_name} must have one label per impression")
        calibration["segments"][segment_name] = {
            str(label): calibration_summary(y[labels == label], p[labels == label], thresholds)
            for label in sorted(set(labels.tolist()), key=str)
        }

    alerts = []
    for name, drift in features.items():
        if drift["status"] != "ok":
            alerts.append(
                {"scope": f"feature:{name}", "status": drift["status"], "psi": drift["psi"], "ks": drift["ks"]}
            )
    slices = [("calibration:overall", calibration["overall"])]
    for segment_name, by_label in calibration["segments"].items():
        slices += [(f"calibration:{segment_name}={label}", s) for label, s in by_label.items()]
    for scope, summary in slices:
        if summary["status"] != "ok":
            alerts.append(
                {
                    "scope": scope,
                    "status": summary["status"],
                    "calibration_ratio": summary["calibration_ratio"],
                    "ece": summary["ece"],
                }
            )
    alerts.sort(key=lambda a: (-STATUS_ORDER[a["status"]], a["scope"]))
    overall = _worst(*[a["status"] for a in alerts]) if alerts else "ok"
    return {
        "n": int(len(y)),
        "overall_status": overall,
        "features": features,
        "calibration": calibration,
        "alerts": alerts,
    }


def _simulate_day(rng: np.random.Generator, n: int, drifted: bool) -> dict:
    """One simulated day of features, predictions, and clicks.

    Predictions come from a fixed scoring rule over the features, and on a
    stable day clicks are drawn at exactly the predicted probability, so
    the model is calibrated by construction and any alert is a false alarm.
    On the drifted day the Android share rises, bids and historical CTR
    features shift up, and Android users click less than the model expects
    (say a client release shrinks the ad slot). The model still scores with
    the old rule, so its Android predictions overpredict while iOS stays
    calibrated. ad_ctr_7d does not move, as a control feature.
    """
    is_android = (rng.random(n) < (0.72 if drifted else 0.50)).astype(float)
    slot = rng.choice(3, size=n, p=[0.25, 0.35, 0.40] if drifted else [1 / 3, 1 / 3, 1 / 3]).astype(float)
    log_bid = rng.normal(-0.2 + (0.45 if drifted else 0.0), 0.6, size=n)
    user_ctr_7d = np.clip(rng.beta(2, 58, size=n) * (1.8 if drifted else 1.0), 0, 0.99)
    ad_ctr_7d = rng.beta(3, 70, size=n)
    logit = -4.0 + 12.0 * user_ctr_7d + 10.0 * ad_ctr_7d + 0.25 * log_bid - 0.35 * slot + 0.15 * is_android
    p = 1.0 / (1.0 + np.exp(-logit))
    true_logit = logit - (0.65 * is_android if drifted else 0.0)
    true_p = 1.0 / (1.0 + np.exp(-true_logit))
    y = (rng.random(n) < true_p).astype(float)
    return {
        "features": {
            "user_ctr_7d": user_ctr_7d,
            "ad_ctr_7d": ad_ctr_7d,
            "log_bid": log_bid,
            "is_android": is_android,
            "slot": slot,
        },
        "y": y,
        "p": p,
        "segments": {
            "device": np.where(is_android == 1, "android", "ios"),
            "slot": slot.astype(int).astype(str),
        },
    }


def simulate_drift_scenario(
    n_per_day: int = 20_000,
    reference_days: int = 7,
    monitored_days: int = 7,
    drifted_day: int = 4,
    seed: int = 7,
) -> dict:
    """A reference week plus a monitored week with one drifted day.

    drifted_day indexes into the monitored days, so with the defaults the
    reference is days 0 to 6, monitoring covers days 7 to 13, and day 11 is
    the drifted one. Everything is simulated and seeded, so the bench
    report reproduces exactly.
    """
    if n_per_day < 100 or reference_days < 1 or monitored_days < 1:
        raise ValueError("need at least 100 impressions per day and one day per window")
    if not 0 <= drifted_day < monitored_days:
        raise ValueError("drifted_day must index into the monitored days")
    rng = np.random.default_rng(seed)
    reference = [_simulate_day(rng, n_per_day, drifted=False) for _ in range(reference_days)]
    reference_features = {
        name: np.concatenate([day["features"][name] for day in reference]) for name in reference[0]["features"]
    }
    days = []
    for i in range(monitored_days):
        day = _simulate_day(rng, n_per_day, drifted=(i == drifted_day))
        day["day"] = reference_days + i
        day["drifted"] = i == drifted_day
        days.append(day)
    return {
        "seed": seed,
        "n_per_day": n_per_day,
        "reference_days": list(range(reference_days)),
        "drifted_day": reference_days + drifted_day,
        "reference_features": reference_features,
        "days": days,
    }
