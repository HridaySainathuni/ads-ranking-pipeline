"""Prove the drift monitor stays quiet on stable days and catches a drifted one.

Simulated scenario from adrank/drift.py: a 7-day reference window, then 7
monitored days of 20,000 impressions each. Day 11 is drifted. The Android
share rises from 50% to 72%, bids and the user historical-CTR feature
shift up, slot mix moves down, and Android users click less than the model
expects while iOS stays calibrated. ad_ctr_7d does not move, as a control.

Each monitored day is compared with the pooled reference window: PSI and
KS per feature, calibration ratio and ECE overall and by device and slot,
with warn and alert thresholds from DriftThresholds. The summary counts
how the stable days did, so a threshold that pages on noise would show up
here instead of in production.

Usage: python bench/drift_monitoring.py [--n-per-day 20000]
Writes reports/drift_monitoring.json. All data is simulated.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank.drift import DEFAULT_THRESHOLDS, monitor_day, simulate_drift_scenario

ROOT = Path(__file__).resolve().parents[1]
SEED = 7


def build_report(n_per_day: int = 20_000) -> dict:
    scenario = simulate_drift_scenario(n_per_day=n_per_day, seed=SEED)
    days = []
    for day in scenario["days"]:
        report = monitor_day(
            scenario["reference_features"], day["features"], day["y"], day["p"], day["segments"]
        )
        days.append({"day": day["day"], "drifted": day["drifted"], **report})

    stable = [d for d in days if not d["drifted"]]
    drifted = next(d for d in days if d["drifted"])
    summary = {
        "stable_days": len(stable),
        "stable_status_counts": {
            status: sum(d["overall_status"] == status for d in stable) for status in ("ok", "warn", "alert")
        },
        "stable_max_psi": max(f["psi"] for d in stable for f in d["features"].values()),
        "stable_max_ks": max(f["ks"] for d in stable for f in d["features"].values()),
        "stable_alerts": [
            {"day": d["day"], **alert} for d in stable for alert in d["alerts"]
        ],
        "drifted_day": drifted["day"],
        "drifted_status": drifted["overall_status"],
        "drifted_alert_scopes": [a["scope"] for a in drifted["alerts"] if a["status"] == "alert"],
        "drifted_warn_scopes": [a["scope"] for a in drifted["alerts"] if a["status"] == "warn"],
    }
    return {
        "note": "simulated days, reference window days 0-6, monitored days 7-13, day 11 drifted",
        "seed": SEED,
        "n_per_day": n_per_day,
        "reference_days": scenario["reference_days"],
        "thresholds": asdict(DEFAULT_THRESHOLDS),
        "summary": summary,
        "days": days,
    }


def main(n_per_day: int) -> dict:
    report = build_report(n_per_day)
    for day in report["days"]:
        worst_feature, drift = max(day["features"].items(), key=lambda item: item[1]["psi"])
        device = day["calibration"]["segments"]["device"]
        print(
            "day", day["day"],
            "drifted" if day["drifted"] else "stable",
            day["overall_status"],
            "max_psi", worst_feature, round(drift["psi"], 4),
            "ratio_overall", round(day["calibration"]["overall"]["calibration_ratio"], 3),
            "ratio_android", round(device["android"]["calibration_ratio"], 3),
            "ratio_ios", round(device["ios"]["calibration_ratio"], 3),
            "alerts", len(day["alerts"]),
        )
    print("summary", json.dumps(report["summary"], indent=2))
    (ROOT / "reports" / "drift_monitoring.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-per-day", type=int, default=20_000)
    main(parser.parse_args().n_per_day)
