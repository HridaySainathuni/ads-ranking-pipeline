import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from drift_monitoring import build_report


def test_report_detects_drifted_day_without_stable_alerts():
    report = build_report(n_per_day=10_000)
    assert [d["day"] for d in report["days"]] == [7, 8, 9, 10, 11, 12, 13]
    assert report["reference_days"] == list(range(7))
    summary = report["summary"]
    assert summary["drifted_day"] == 11
    assert summary["drifted_status"] == "alert"
    assert "feature:log_bid" in summary["drifted_alert_scopes"]
    assert "calibration:device=android" in summary["drifted_alert_scopes"]
    # Stable days may warn on segment noise, but none alerts, and their
    # feature drift stays orders of magnitude below the drifted day.
    assert summary["stable_status_counts"]["alert"] == 0
    drifted = next(d for d in report["days"] if d["drifted"])
    assert summary["stable_max_psi"] < 0.01 < drifted["features"]["user_ctr_7d"]["psi"]
    # iOS is the calibrated control segment on the drifted day.
    assert drifted["calibration"]["segments"]["device"]["ios"]["status"] == "ok"
