"""Repeated-seed exploration and OPE experiment, without Spark startup.

The simulator uses fixed CPC equal to bid for additive revenue; this is not
the slate-dependent generalized second-price auction. Features use the
existing FeatureStore and strictly historical seven-day snapshots.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank import ope, world
from adrank.feature_store import FeatureStore
from adrank.features import AGGREGATES, PRIOR_IMPS, WINDOW_DAYS
from adrank.metrics import summarize
from adrank.models import train_gbdt

ROOT = Path(__file__).resolve().parents[1]
EPSILON = 0.25
CLIP = 10.0
SEEDS = range(7, 15)
REQUESTS_PER_DAY = 1500


def snapshot(log: pd.DataFrame, views: pd.DataFrame, day: int) -> FeatureStore:
    recent = log[(log.day >= day - WINDOW_DAYS) & (log.day < day)]
    organic = views[(views.day >= day - WINDOW_DAYS) & (views.day < day)]
    prior = float(recent.click.mean())
    tables = {}
    for name, keys in AGGREGATES:
        agg = recent.groupby(keys).click.agg(["sum", "count"]).reset_index()
        agg[f"{name}_ctr_7d"] = (agg["sum"] + PRIOR_IMPS * prior) / (agg["count"] + PRIOR_IMPS)
        agg[f"{name}_log_imps_7d"] = np.log1p(agg["count"])
        tables[name] = agg
    tables["user_views"] = organic.groupby("user_id").size().reset_index(name="user_views")
    tables["user_cat_views"] = organic.groupby(["user_id", "category"]).size().reset_index(name="cat_views")
    return FeatureStore(tables, prior)


def frame(store: FeatureStore, rows: pd.DataFrame) -> pd.DataFrame:
    result = store.feature_frame(rows)
    result["click"] = rows.click.to_numpy()
    return result


def seed_run(seed: int, requests: int = REQUESTS_PER_DAY) -> dict:
    w = world.make_world(n_users=1000, n_ads=300, n_advertisers=30, seed=seed)
    batch = world.log_exploration(w, n_days=14, requests_per_day=requests, seed=seed + 100, epsilon=EPSILON)
    log = pd.DataFrame(batch.impressions)
    views = pd.DataFrame(world.log_content_views(w, seed=seed + 200))
    train, weights = [], []
    k = batch.candidates.shape[1]
    for day in range(7, 12):
        rows = log[log.day == day]
        train.append(frame(snapshot(log, views, day), rows))
        weights.append((1 / k) / rows.propensity.to_numpy())
    training = pd.concat(train, ignore_index=True)
    calibration_rows = log[log.day == 12]
    calibration = frame(snapshot(log, views, 12), calibration_rows)
    models = {
        "unweighted": train_gbdt(training, calibration, n_trees=60, seed=seed),
        "ipw": train_gbdt(training, calibration, n_trees=60, seed=seed,
                          sample_weight=np.concatenate(weights),
                          calibration_weight=(1 / k) / calibration_rows.propensity.to_numpy()),
    }
    store = snapshot(log, views, 13)
    uniform = world.log_exploration(w, n_days=1, requests_per_day=requests, seed=seed + 300, epsilon=1)
    test = frame(store, pd.DataFrame(uniform.impressions))
    metrics = {name: summarize(test.click.to_numpy(), model.predict(test)) for name, model in models.items()}

    # Target policy is deterministic, based on past organic views and bids.
    # The same requests/slots are graded against expected clicks from true_ctr.
    rows = log[log.day == 13].reset_index(drop=True)
    candidates = batch.candidates[-requests:]
    users = rows.user_id.to_numpy()[::world.N_SLOTS]
    hours = rows.hour.to_numpy()[::world.N_SLOTS]
    rr = np.repeat(np.arange(requests), k)
    candidate_ads = candidates.reshape(-1)
    candidate_rows = pd.DataFrame({
        "user_id": users[rr], "ad_id": candidate_ads,
        "advertiser_id": w.ad_advertiser[candidate_ads], "category": w.ad_category[candidate_ads],
        "bid": w.ad_bid[candidate_ads], "device": world.DEVICES[w.user_device[users[rr]]],
        "hour": hours[rr], "slot": 0,
    })
    candidate_features = store.feature_frame(candidate_rows)
    shares = candidate_features.user_cat_view_share_7d.to_numpy().reshape(requests, k)
    target_order = np.argsort(-(0.02 + shares) * w.ad_bid[candidates], axis=1, kind="stable")[:, :world.N_SLOTS]
    target_ads = np.take_along_axis(candidates, target_order, axis=1).reshape(-1)
    target_rows = rows.copy()
    target_rows["ad_id"] = target_ads
    target_rows["advertiser_id"] = w.ad_advertiser[target_ads]
    target_rows["category"] = w.ad_category[target_ads]
    target_rows["bid"] = w.ad_bid[target_ads]
    matched = (rows.ad_id.to_numpy() == target_ads).astype(float)
    model = models["unweighted"]
    q = model.predict(store.feature_frame(rows))
    v = model.predict(store.feature_frame(target_rows))
    truth = world.true_ctr(w, rows.user_id.to_numpy(), target_ads, rows.hour.to_numpy(), rows.slot.to_numpy())

    # Fixed CPC means the realized revenue for a given ad/slot is click * bid.
    results = {}
    for metric, logged_price, target_price in (
        ("ctr", np.ones(len(rows)), np.ones(len(rows))),
        ("revenue_per_impression", rows.bid.to_numpy(), target_rows.bid.to_numpy()),
    ):
        estimates = ope.evaluate(rows.click.to_numpy() * logged_price, rows.propensity.to_numpy(), matched,
                                 q * logged_price, v * target_price, clip=CLIP)
        results[metric] = {
            "truth": float(np.mean(truth * target_price)),
            "estimates": {name: {"value": x.value, "ess": x.effective_sample_size} for name, x in estimates.items()},
        }

    # Exact logging/exploitation policy expectations on the same held-out requests.
    slot = np.broadcast_to(np.arange(world.N_SLOTS)[None, :, None], (requests, world.N_SLOTS, k))
    ads = np.broadcast_to(candidates[:, None, :], slot.shape)
    p = world.true_ctr(w, users[:, None, None], ads, hours[:, None, None], slot)
    greedy = world.slate_propensities(w.ad_bid[candidates], 0.0)
    mixed = batch.propensities[-requests:]
    costs = {}
    for metric, reward in (("ctr", p), ("revenue_per_impression", p * w.ad_bid[ads])):
        base, explored = (float((policy * reward).sum(axis=2).mean()) for policy in (greedy, mixed))
        costs[metric] = {"greedy": base, "exploration": explored, "cost": base - explored}
    return {"seed": seed, "ope": results, "offline": metrics, "exploration": costs}


def run(seeds=SEEDS, requests: int = REQUESTS_PER_DAY) -> dict:
    runs = [seed_run(seed, requests) for seed in seeds]
    aggregate = {}
    for metric in runs[0]["ope"]:
        aggregate[metric] = {}
        for name in runs[0]["ope"][metric]["estimates"]:
            samples = [r["ope"][metric]["estimates"][name] for r in runs]
            errors = np.array([x["value"] - r["ope"][metric]["truth"]
                               for x, r in zip(samples, runs) if x["value"] is not None])
            aggregate[metric][name] = {
                "bias": float(errors.mean()), "variance_of_error": float(errors.var(ddof=1)) if len(errors) > 1 else None,
                "mean_ess": float(np.mean([x["ess"] for x in samples])),
                "defined_runs": int(len(errors)),
            }
    return {"epsilon": EPSILON, "clip": CLIP, "requests_per_day": requests,
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
            "revenue_definition": "fixed CPC equal to bid, dollars per impression",
            "seeds": runs, "aggregate": aggregate,
            "offline_mean": {name: {metric: float(np.mean([r["offline"][name][metric] for r in runs]))
                                    for metric in runs[0]["offline"][name]} for name in runs[0]["offline"]},
            "exploration_mean": {metric: {key: float(np.mean([r["exploration"][metric][key] for r in runs]))
                                         for key in runs[0]["exploration"][metric]}
                                 for metric in runs[0]["exploration"]}}


if __name__ == "__main__":
    report = run()
    path = ROOT / "reports" / "exploration_ipw.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path)
