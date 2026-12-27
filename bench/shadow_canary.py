"""Shadow and canary bench on simulated requests.

Simulated traffic, simulated models. The champion and candidate are two
logistic scorers over synthetic candidate features; the candidate's weights
are a perturbed copy of the champion's, so disagreement is the size a
retrained model would plausibly show, not a measured property of any real
model. Measures:

- Shadow disagreement over 2,000 requests x 20 candidates: mean/p95/max
  absolute pCTR difference, placement overlap, top-1 agreement. Shadow
  placements are asserted identical to champion-only placements.
- Canary routing exactness: routed share over 20,000 user ids at 1/5/10%
  target shares, with the version-salted hash in adrank/deployment.py.
- Added latency of shadow scoring: per-request latency champion-only vs
  shadow (both models score), p50/p99. In-process, this machine, trivial
  scorers: the point is the second pass roughly doubles scoring cost, not
  the absolute microseconds.
- Rollback detection: a deliberately miscalibrated candidate (predicts
  0.06 against a 0.03 true click rate) fed to the canary health check in
  batches of 500 impressions; impressions until the calibration alert
  rolls the canary back, and a healthy candidate that does not roll back.

Writes reports/shadow_canary.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank.deployment import DeploymentController, in_canary, latency_summary

SEED = 11
N_REQUESTS = 2_000
N_CANDIDATES = 20
N_FEATURES = 32
N_SLOTS = 3
CANDIDATE_VERSION = "gbdt-v2"
CANARY_SHARES = [0.01, 0.05, 0.10]
N_USERS = 20_000


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    rng = np.random.default_rng(SEED)
    champion_weights = rng.normal(0, 0.35, N_FEATURES)
    candidate_weights = champion_weights + rng.normal(0, 0.08, N_FEATURES)

    def champion_scorer(features):
        return sigmoid(features @ champion_weights - 3.2)

    def candidate_scorer(features):
        return sigmoid(features @ candidate_weights - 3.05)

    requests = [
        (rng.normal(0, 1, (N_CANDIDATES, N_FEATURES)), rng.uniform(0.2, 4.0, N_CANDIDATES))
        for _ in range(N_REQUESTS)
    ]

    champion_only = DeploymentController(CANDIDATE_VERSION)
    shadow = DeploymentController(CANDIDATE_VERSION)
    shadow.enable_shadow()

    disagreements = []
    champion_latencies, shadow_latencies = [], []
    placements_identical = True
    for user_id, (features, bid) in enumerate(requests):
        base = champion_only.rank(user_id, features, bid, N_SLOTS, champion_scorer, candidate_scorer)
        shadowed = shadow.rank(user_id, features, bid, N_SLOTS, champion_scorer, candidate_scorer)
        placements_identical &= bool(
            np.array_equal(base.winners, shadowed.winners) and np.allclose(base.prices, shadowed.prices)
        )
        disagreements.append(shadowed.disagreement)
        champion_latencies.append(base.total_latency_ms)
        shadow_latencies.append(shadowed.total_latency_ms)
    assert placements_identical, "shadow scoring changed placements"

    def agg(key):
        values = np.array([d[key] for d in disagreements], dtype=float)
        return {
            "mean": round(float(values.mean()), 6),
            "p95": round(float(np.percentile(values, 95)), 6),
            "max": round(float(values.max()), 6),
        }

    champion_latency = latency_summary(champion_latencies)
    shadow_latency = latency_summary(shadow_latencies)

    canary = {}
    for share in CANARY_SHARES:
        routed = sum(in_canary(u, CANDIDATE_VERSION, share) for u in range(N_USERS))
        canary[f"share_{share:g}"] = {
            "target_share": share,
            "routed_users": routed,
            "routed_share": round(routed / N_USERS, 6),
        }

    # Rollback detection on injected miscalibration, checked per batch.
    def detection_run(predicted_pctr, true_ctr=0.03, batch=500, max_batches=40):
        controller = DeploymentController(CANDIDATE_VERSION, min_health_samples=2000)
        controller.start_canary(0.05)
        clicks, predictions = [], []
        for batch_index in range(1, max_batches + 1):
            clicks.extend((rng.random(batch) < true_ctr).astype(float))
            predictions.extend([predicted_pctr] * batch)
            result = controller.check_canary_health(np.array(clicks), np.array(predictions))
            if result["action"] == "rolled_back":
                return {
                    "rolled_back": True,
                    "impressions_to_detection": batch_index * batch,
                    "calibration_ratio_at_detection": round(result["calibration_ratio"], 4),
                    "ece_at_detection": round(result["ece"], 6),
                    "mode_after": controller.mode,
                }
        return {"rolled_back": False, "impressions_checked": max_batches * batch, "mode_after": controller.mode}

    report = {
        "simulated": True,
        "setup": {
            "seed": SEED,
            "requests": N_REQUESTS,
            "candidates_per_request": N_CANDIDATES,
            "features_per_candidate": N_FEATURES,
            "slots": N_SLOTS,
            "candidate_version": CANDIDATE_VERSION,
            "models": "logistic scorers over synthetic features; candidate weights are the "
                      "champion weights plus N(0, 0.08) noise and a +0.15 intercept shift",
            "latency": "in-process per-request wall time on the bench machine, trivial scorers; "
                       "read the ratio, not the absolute microseconds",
        },
        "shadow": {
            "placements_identical_to_champion_only": placements_identical,
            "mean_abs_pctr_diff": agg("mean_abs_pctr_diff"),
            "max_abs_pctr_diff": agg("max_abs_pctr_diff"),
            "mean_signed_pctr_diff": agg("mean_signed_pctr_diff"),
            "placement_overlap": agg("placement_overlap"),
            "top1_agree_share": round(float(np.mean([d["top1_agree"] for d in disagreements])), 6),
        },
        "canary_routing": {"users": N_USERS, **canary},
        "latency_ms": {
            "champion_only": {k: round(v, 6) if isinstance(v, float) else v for k, v in champion_latency.items()},
            "shadow_both_models": {k: round(v, 6) if isinstance(v, float) else v for k, v in shadow_latency.items()},
            "added_p50_ms": round(shadow_latency["p50_ms"] - champion_latency["p50_ms"], 6),
            "added_p99_ms": round(shadow_latency["p99_ms"] - champion_latency["p99_ms"], 6),
            "p50_ratio": round(shadow_latency["p50_ms"] / champion_latency["p50_ms"], 4),
        },
        "rollback": {
            "miscalibrated_candidate_predicts_0.06_true_0.03": detection_run(0.06),
            "healthy_candidate_predicts_0.03_true_0.03": detection_run(0.03),
            "health_check": "calibration ratio/ECE alert bands from adrank/drift.py, "
                            "checked every 500 impressions, minimum 2000 impressions before acting",
        },
    }
    out = Path("reports/shadow_canary.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
