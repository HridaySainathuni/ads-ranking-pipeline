"""Model registry wiring bench: register, shadow, canary, rollback, promote.

Simulated data, real wiring. Two GBDTs train on a synthetic feature table
(the same shape as tests/conftest.py: 15 feature columns, click label from
two of them), export to ONNX, and register in a temporary local registry
with measured holdout metrics and ONNX parity. Serving then loads the
champion from the registry pointers (there is no server_model.onnx in this
bench), and the bench measures, through POST /rank-shaped Ranker calls:

- shadow: placements identical to champion-only, disagreement recorded;
- canary at 5%: exact routed counts over 20,000 user ids, split by A/B arm,
  because control users are never canaried (see adrank/serving.py), so the
  effective exposure is the routed share of treatment users;
- rollback: a deliberately miscalibrated candidate health check rolls the
  canary back, the rollback persists in the registry, and a fresh app built
  from the same registry restores rolled_back instead of resurrecting it;
- promotion: candidate becomes champion in the pointers and serving picks
  it up on reload, with the old champion kept as the rollback target;
- added latency of shadow scoring through /rank, p50/p99, in-process.

Writes reports/model_registry.json. The registry itself is a temp directory
that is deleted; the report records the metadata that was registered.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank import models, onnx_export, serving
from adrank.assignment import assign_arm
from adrank.deployment import DeploymentController, in_canary, latency_summary
from adrank.feature_store import FeatureStore
from adrank.features import FEATURE_COLUMNS
from adrank.metrics import summarize
from adrank.registry import ModelRegistry

SEED = 23
N_ROWS = 24_000
N_USERS = 20_000
CANARY_SHARE = 0.05
CHAMPION = "gbdt-v1"
CANDIDATE = "gbdt-v2"


def feature_table(rng: np.random.Generator, n: int) -> pd.DataFrame:
    df = pd.DataFrame(rng.random((n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    logit = -3 + 3 * df["user_cat_view_share_7d"] + 2 * df["ad_ctr_7d"] + df["user_ctr_7d"]
    df["click"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def feature_store(rng: np.random.Generator) -> FeatureStore:
    # Varied entities, so shadow requests differ from each other instead of
    # replaying one prior-only request 500 times.
    users = np.arange(N_USERS)
    ads = np.arange(100)
    advertisers = np.arange(20)
    tables = {
        "user": pd.DataFrame(
            {"user_id": users, "user_ctr_7d": rng.uniform(0.01, 0.12, len(users)),
             "user_log_imps_7d": rng.uniform(0, 4, len(users))}
        ),
        "ad": pd.DataFrame(
            {"ad_id": ads, "ad_ctr_7d": rng.uniform(0.005, 0.15, len(ads)),
             "ad_log_imps_7d": rng.uniform(0, 6, len(ads))}
        ),
        "advertiser": pd.DataFrame(
            {"advertiser_id": advertisers,
             "advertiser_ctr_7d": rng.uniform(0.01, 0.1, len(advertisers)),
             "advertiser_log_imps_7d": rng.uniform(0, 7, len(advertisers))}
        ),
        "user_cat": pd.DataFrame(
            {"user_id": users, "category": users % 16,
             "user_cat_ctr_7d": rng.uniform(0.01, 0.15, len(users)),
             "user_cat_log_imps_7d": rng.uniform(0, 3, len(users))}
        ),
        "user_views": pd.DataFrame({"user_id": users, "user_views": rng.integers(0, 200, len(users))}),
        "user_cat_views": pd.DataFrame(
            {"user_id": users, "category": users % 16, "cat_views": rng.integers(0, 80, len(users))}
        ),
    }
    return FeatureStore(tables, global_ctr=0.03)


def git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10, check=False
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def register_model(registry: ModelRegistry, version: str, model, holdout: pd.DataFrame, tmp: Path) -> dict:
    artifact = tmp / f"{version}.onnx"
    onnx_export.export(model, artifact)
    served = onnx_export.OnnxClickModel(artifact)
    X = holdout[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    onnx_pctr = served.predict(X)
    parity = float(np.max(np.abs(onnx_pctr - model.predict(holdout))))
    metrics = summarize(holdout["click"].to_numpy(), onnx_pctr)
    record = registry.register(
        version,
        artifact,
        git_sha=git_sha(),
        training_data_window="simulated feature table: 16k train, 4k calibrate, 4k holdout (seed 23)",
        auc=metrics["auc"],
        normalized_entropy=metrics["normalized_entropy"],
        calibration_ratio=metrics["calibration_ratio"],
        onnx_parity_diff=parity,
        feature_columns=tuple(FEATURE_COLUMNS),
    )
    return {
        "version": record.version,
        "auc": round(record.auc, 6),
        "normalized_entropy": round(record.normalized_entropy, 6),
        "calibration_ratio": round(record.calibration_ratio, 6),
        "onnx_parity_diff": record.onnx_parity_diff,
        "artifact_size_bytes": record.artifact_size_bytes,
        "artifact_sha256": record.artifact_sha256,
        "calibration_curve_points": len(record.calibration_curve["x"]),
    }


def rank_request(user_id: int, rng: np.random.Generator) -> serving.RankRequest:
    ad_ids = rng.choice(100, size=20, replace=False)
    return serving.RankRequest(
        user_id=user_id,
        hour=int(rng.integers(0, 24)),
        device="android" if rng.random() < 0.5 else "ios",
        candidates=[
            {"ad_id": int(ad), "advertiser_id": int(ad // 5), "category": int(ad % 16),
             "bid": float(rng.lognormal(0, 0.7))}
            for ad in ad_ids
        ],
    )


def main() -> None:
    rng = np.random.default_rng(SEED)
    table = feature_table(rng, N_ROWS)
    train, calib, holdout = table.iloc[:16_000], table.iloc[16_000:20_000], table.iloc[20_000:]
    champion_model = models.train_gbdt(train.iloc[:8_000], calib, n_trees=60, max_depth=4, seed=1)
    candidate_model = models.train_gbdt(train, calib, n_trees=120, max_depth=3, seed=2)

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp = Path(tmp_name)
        registry = ModelRegistry(tmp / "registry")
        registered = [
            register_model(registry, CHAMPION, champion_model, holdout, tmp),
            register_model(registry, CANDIDATE, candidate_model, holdout, tmp),
        ]
        registry.set_champion(CHAMPION)
        registry.set_candidate(CANDIDATE)

        store = feature_store(rng)
        champion_rec, champion_path = registry.resolve("champion")
        candidate_rec, candidate_path = registry.resolve("candidate")
        controller = DeploymentController(CANDIDATE, champion_version=CHAMPION)
        ranker = serving.Ranker(
            store,
            onnx_export.OnnxClickModel(champion_path),
            candidate_model=onnx_export.OnnxClickModel(candidate_path),
            champion_version=champion_rec.version,
            candidate_version=candidate_rec.version,
            controller=controller,
            registry=registry,
        )
        treatment = [u for u in range(N_USERS) if assign_arm(u) == "treatment"]
        control = [u for u in range(N_USERS) if assign_arm(u) == "control"]
        requests = {u: rank_request(u, rng) for u in treatment[:2000]}

        # Shadow: placements must be the champion's, disagreement recorded.
        shadow_users = treatment[:500]
        before = {u: ranker.rank(requests[u]) for u in shadow_users}
        ranker.enable_shadow()
        disagreements = []
        placements_identical = True
        for user in shadow_users:
            body = ranker.rank(requests[user])
            placements_identical &= [p.ad_id for p in body.placements] == [
                p.ad_id for p in before[user].placements
            ]
            placements_identical &= body.served_by == "champion" and body.shadow_scored
            disagreements.append(body.disagreement)
        assert placements_identical, "shadow scoring changed placements"
        shadow = {
            "requests": len(shadow_users),
            "placements_identical_to_champion_only": placements_identical,
            "mean_abs_pctr_diff": round(float(np.mean([d["mean_abs_pctr_diff"] for d in disagreements])), 6),
            "max_abs_pctr_diff": round(float(np.max([d["max_abs_pctr_diff"] for d in disagreements])), 6),
            "placement_overlap_mean": round(float(np.mean([d["placement_overlap"] for d in disagreements])), 6),
            "top1_agree_share": round(float(np.mean([d["top1_agree"] for d in disagreements])), 6),
        }

        # Latency: champion-only vs shadow through the full rank path.
        def latencies(users):
            return [ranker.rank(requests[u]).latency_ms for u in users]

        shadow_latency = latency_summary(latencies(shadow_users))
        ranker.champion_only()
        champion_latency = latency_summary(latencies(shadow_users))

        # Canary routing exactness, by arm. Control is never canaried, so the
        # routed share of all users is roughly half the nominal share.
        routed_treatment = [u for u in treatment if in_canary(u, CANDIDATE, CANARY_SHARE)]
        routed_control_hash = [u for u in control if in_canary(u, CANDIDATE, CANARY_SHARE)]
        ranker.start_canary(CANARY_SHARE)
        served_candidate = [u for u in treatment[:2000] if ranker.rank(requests[u]).served_by == "candidate"]
        expected_candidate = [u for u in treatment[:2000] if in_canary(u, CANDIDATE, CANARY_SHARE)]
        assert served_candidate == expected_candidate
        canary = {
            "target_share": CANARY_SHARE,
            "users": N_USERS,
            "treatment_users": len(treatment),
            "control_users": len(control),
            "routed_treatment_users": len(routed_treatment),
            "routed_share_of_treatment": round(len(routed_treatment) / len(treatment), 6),
            "routed_share_of_all_users": round(len(routed_treatment) / N_USERS, 6),
            "control_users_hash_routed_but_never_served_candidate": len(routed_control_hash),
            "served_candidate_matches_hash_on_first_2000_treatment": served_candidate == expected_candidate,
        }

        # Rollback on injected miscalibration, persisted and restored.
        clicks = (rng.random(5_000) < 0.03).astype(float)
        health = ranker.check_canary_health(clicks, np.full(5_000, 0.06))
        assert health["action"] == "rolled_back"
        persisted = ModelRegistry(tmp / "registry").deployment_state()
        body = ranker.rank(requests[treatment[0]])
        rollback = {
            "health_action": health["action"],
            "calibration_ratio_at_detection": round(health["calibration_ratio"], 4),
            "persisted_mode": persisted["mode"],
            "served_by_after_rollback": body.served_by,
            "shadow_scored_after_rollback": body.shadow_scored,
        }

        # Promotion: pointers move, serving reloads, old champion is the
        # rollback target.
        registry.promote_candidate()
        state = ranker.reload_from_registry()
        body = ranker.rank(requests[treatment[0]])
        promotion = {
            "champion_after_promotion": state["champion_version"],
            "candidate_after_promotion": state["candidate_version"],
            "previous_champion_kept_for_rollback": registry.pointers()["previous_champion"],
            "served_model_version_after_reload": body.model_version,
        }

    report = {
        "simulated": True,
        "setup": {
            "seed": SEED,
            "rows": N_ROWS,
            "models": "GBDT champion 60 trees depth 4 on 8k rows, candidate 120 trees depth 3 "
                      "on 16k rows, same simulated feature table; metrics on the 4k holdout",
            "registry": "temporary local-filesystem registry, deleted after the bench; "
                        "serving loads the champion from the registry pointer, no server_model.onnx",
            "latency": "in-process Ranker.rank wall time, 20 candidates, this machine; "
                       "read the shadow delta, not the absolute milliseconds",
        },
        "registered": registered,
        "shadow": shadow,
        "latency_ms": {
            "champion_only": {k: round(v, 6) if isinstance(v, float) else v for k, v in champion_latency.items()},
            "shadow_both_models": {k: round(v, 6) if isinstance(v, float) else v for k, v in shadow_latency.items()},
            "added_p50_ms": round(shadow_latency["p50_ms"] - champion_latency["p50_ms"], 6),
            "added_p99_ms": round(shadow_latency["p99_ms"] - champion_latency["p99_ms"], 6),
        },
        "canary": canary,
        "rollback": rollback,
        "promotion": promotion,
        "limits": [
            "local-filesystem registry for one serving process; no hosted registry, "
            "access control, or cross-process consistency",
            "control arm is never shadow-scored or canaried, so canary exposure is "
            "the routed share of treatment users only",
            "candidate scoring errors surface as request errors; shadow is not fail-open",
            "all data simulated; holdout metrics describe the synthetic table, not production, "
            "and serving-feature ranges differ from the synthetic training table, so shadow "
            "disagreement size is not representative of a retrained production model",
        ],
    }
    out = Path("reports/model_registry.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
