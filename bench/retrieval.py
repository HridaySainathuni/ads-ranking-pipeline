"""Two-tower retrieval: recall against the true click model, retrieve-then-rank.

Simulated world, same split as scripts/run_pipeline.py: towers and the GBDT
train on days 7-11 impressions, GBDT calibration on day 12, retrieval and
the end-to-end simulation read feature snapshots as of day 14 (days 7-13
only). Tower input features are the day-7 snapshot during training and the
refreshed day-14 snapshot at retrieval time, the usual train/serve cadence.

Search is exact brute force over all 2,000 ad embeddings, labelled exact,
not approximate. Recall is measured against the true click model oracle
(top-K by true CTR at slot 0, hour 12), not against search itself.

End-to-end arms share the same simulated requests: random 20 candidates
(today's system), retrieved top 20, and retrieved top 100, each reranked by
the calibrated GBDT and priced by the GSP auction. Clicks are drawn from
the true model with common random numbers across arms.

GBDT features are recomputed in numpy with the same 7-day point-in-time
window, prior smoothing, column order, and hyperparameters as
adrank/features.py and adrank/models.py, so this bench needs no Spark.

Usage: python bench/retrieval.py
Writes reports/retrieval.json. All data is simulated.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank.auction import rank_batch
from adrank.retrieval import ExactIndex, TwoTowerModel, ad_features, recall_at_k, user_features
from adrank.world import N_CATEGORIES, N_SLOTS, log_content_views, log_impressions, make_world, true_ctr

ROOT = Path(__file__).resolve().parents[1]
PRIOR_IMPS = 50.0
PRIOR_VIEWS = 2.0
# Same order as adrank.features.FEATURE_COLUMNS, duplicated to avoid the
# pyspark import in a bench that recomputes features in numpy.
FEATURE_COLUMNS = [
    "user_ctr_7d", "ad_ctr_7d", "advertiser_ctr_7d", "user_cat_ctr_7d",
    "user_log_imps_7d", "ad_log_imps_7d", "advertiser_log_imps_7d", "user_cat_log_imps_7d",
    "user_cat_view_share_7d", "user_log_views_7d", "log_bid", "slot", "is_android",
    "hour_sin", "hour_cos",
]


class Aggregates:
    """Daily impression/click counts per entity with 7-day window reads."""

    def __init__(self, imp: dict, views: dict, n_users: int, n_ads: int, n_advertisers: int):
        self.n_days = int(imp["day"].max()) + 1
        self.global_ctr = float(imp["click"].mean())
        self.daily = {}
        keys = {
            "user": (imp["user_id"], n_users),
            "ad": (imp["ad_id"], n_ads),
            "advertiser": (imp["advertiser_id"], n_advertisers),
            "user_cat": (imp["user_id"] * N_CATEGORIES + imp["category"], n_users * N_CATEGORIES),
        }
        for name, (ids, size) in keys.items():
            imps = np.zeros((self.n_days, size))
            clicks = np.zeros((self.n_days, size))
            np.add.at(imps, (imp["day"], ids), 1.0)
            np.add.at(clicks, (imp["day"], ids), imp["click"].astype(float))
            self.daily[name] = (np.vstack([np.zeros(size), np.cumsum(imps, axis=0)]),
                                np.vstack([np.zeros(size), np.cumsum(clicks, axis=0)]))
        cat_views = np.zeros((self.n_days, n_users * N_CATEGORIES))
        np.add.at(cat_views, (views["day"], views["user_id"] * N_CATEGORIES + views["category"]), 1.0)
        self.cat_views = np.vstack([np.zeros(n_users * N_CATEGORIES), np.cumsum(cat_views, axis=0)])
        self.n_users = n_users

    def _window(self, prefix: np.ndarray, as_of_day: int) -> np.ndarray:
        lo = max(0, as_of_day - 7)
        return prefix[as_of_day] - prefix[lo]

    def snapshot(self, name: str, as_of_day: int) -> tuple[np.ndarray, np.ndarray]:
        """Smoothed CTR and log-impressions per entity, days as_of-7..as_of-1."""
        imps = self._window(self.daily[name][0], as_of_day)
        clicks = self._window(self.daily[name][1], as_of_day)
        ctr = (clicks + PRIOR_IMPS * self.global_ctr) / (imps + PRIOR_IMPS)
        return ctr, np.log1p(imps)

    def view_shares(self, as_of_day: int) -> tuple[np.ndarray, np.ndarray]:
        cat = self._window(self.cat_views, as_of_day).reshape(self.n_users, N_CATEGORIES)
        total = cat.sum(axis=1, keepdims=True)
        shares = (cat + PRIOR_VIEWS / N_CATEGORIES) / (total + PRIOR_VIEWS)
        return shares, np.log1p(total.reshape(-1))


def gbdt_features(world, agg: Aggregates, users, ads, hours, as_of_day: int) -> np.ndarray:
    """15-column feature matrix for (user, ad) pairs from a day snapshot."""
    snap = {name: agg.snapshot(name, as_of_day) for name in ("user", "ad", "advertiser", "user_cat")}
    shares, log_views = agg.view_shares(as_of_day)
    cats = world.ad_category[ads]
    advs = world.ad_advertiser[ads]
    uc = users * N_CATEGORIES + cats
    angle = hours / 24.0 * 2 * np.pi
    return np.column_stack([
        snap["user"][0][users], snap["ad"][0][ads], snap["advertiser"][0][advs], snap["user_cat"][0][uc],
        snap["user"][1][users], snap["ad"][1][ads], snap["advertiser"][1][advs], snap["user_cat"][1][uc],
        shares[users, cats], log_views[users], np.log(world.ad_bid[ads]),
        np.zeros(len(users)), world.user_device[users], np.sin(angle), np.cos(angle),
    ]).astype(np.float32)


def gbdt_row_features(world, agg: Aggregates, imp: dict, mask: np.ndarray) -> np.ndarray:
    """Point-in-time features for logged rows: each row reads its own day window."""
    rows = np.where(mask)[0]
    out = np.zeros((len(rows), len(FEATURE_COLUMNS)), dtype=np.float32)
    for day in sorted(set(imp["day"][rows].tolist())):
        sel = rows[imp["day"][rows] == day]
        feats = gbdt_features(world, agg, imp["user_id"][sel], imp["ad_id"][sel], imp["hour"][sel], day)
        feats[:, 11] = imp["slot"][sel]
        out[np.searchsorted(rows, sel)] = feats
    return out


def tower_inputs(world, agg: Aggregates, as_of_day: int):
    shares, _ = agg.view_shares(as_of_day)
    user_ctr, user_log = agg.snapshot("user", as_of_day)
    ad_ctr, ad_log = agg.snapshot("ad", as_of_day)
    u_feats = user_features(shares, user_ctr, user_log)
    a_feats = ad_features(world.ad_category, np.log(world.ad_bid), ad_ctr, ad_log)
    return u_feats, a_feats


def simulate_arm(world, agg, gbdt, calib, users, hours, cand, uniforms) -> dict:
    n_req, n_cand = cand.shape
    feats = gbdt_features(
        world, agg, np.repeat(users, n_cand), cand.reshape(-1), np.repeat(hours, n_cand), 14
    )
    raw = gbdt.predict_proba(feats)[:, 1]
    pctr = np.interp(raw, calib[0], calib[1]).reshape(n_req, n_cand)
    winners, prices = rank_batch(pctr, world.ad_bid[cand], N_SLOTS)
    shown = np.take_along_axis(cand, winners, axis=1)
    slots = np.broadcast_to(np.arange(N_SLOTS), shown.shape)
    p_click = true_ctr(world, np.repeat(users, N_SLOTS), shown.reshape(-1),
                       np.repeat(hours, N_SLOTS), slots.reshape(-1)).reshape(shown.shape)
    clicks = uniforms < p_click
    return {
        "candidates_per_request": int(n_cand),
        "ctr": float(clicks.mean()),
        "expected_ctr_true_model": float(p_click.mean()),
        "clicks_per_1000_requests": float(clicks.sum(axis=1).mean() * 1000),
        "revenue_per_1000_requests": float((clicks * prices).sum(axis=1).mean() * 1000),
    }


def build_report() -> dict:
    world = make_world()
    imp = log_impressions(world)
    views = log_content_views(world)
    agg = Aggregates(imp, views, world.n_users, world.n_ads, int(world.ad_advertiser.max()) + 1)

    # Towers: day-7 input snapshot, clicked pairs from days 7-11.
    u_feats7, a_feats7 = tower_inputs(world, agg, 7)
    train_mask = (imp["day"] >= 7) & (imp["day"] <= 11)
    click_mask = train_mask & (imp["click"] == 1)
    exposure = np.bincount(imp["ad_id"][train_mask], minlength=world.n_ads).astype(float)
    log_q = np.log(np.maximum(exposure, 1.0) / exposure.sum())
    model = TwoTowerModel.init(n_advertisers=int(world.ad_advertiser.max()) + 1)
    started = time.perf_counter()
    history = model.fit(u_feats7, a_feats7, world.ad_advertiser,
                        imp["user_id"][click_mask], imp["ad_id"][click_mask], log_q, epochs=30)
    train_seconds = time.perf_counter() - started

    # Retrieval with refreshed day-14 inputs, exact search.
    u_feats14, a_feats14 = tower_inputs(world, agg, 14)
    started = time.perf_counter()
    ad_emb = model.embed_ads(a_feats14, world.ad_advertiser)
    index = ExactIndex(ad_emb)
    build_seconds = time.perf_counter() - started
    user_emb = model.embed_users(u_feats14)

    rng = np.random.default_rng(31)
    sample_users = rng.choice(world.n_users, size=2000, replace=False)
    retrieved, _ = index.search(user_emb[sample_users], k=100)
    all_ads = np.tile(np.arange(world.n_ads), len(sample_users))
    oracle_p = true_ctr(world, np.repeat(sample_users, world.n_ads), all_ads,
                        np.full(len(all_ads), 12), np.zeros(len(all_ads), dtype=int))
    oracle = np.argsort(-oracle_p.reshape(len(sample_users), world.n_ads), axis=1)
    recall = {f"recall_at_{k}": recall_at_k(retrieved[:, :k], oracle[:, :k]) for k in (10, 50, 100)}
    oracle_top10_capture = float(np.mean([
        len(set(r.tolist()) & set(o.tolist())) / 10 for r, o in zip(retrieved, oracle[:, :10])
    ]))

    latencies = []
    for u in sample_users[:200]:
        started = time.perf_counter()
        index.search(user_emb[u : u + 1], k=100)
        latencies.append((time.perf_counter() - started) * 1000)

    # GBDT reranker, same split and hyperparameters as the pipeline.
    x_train = gbdt_row_features(world, agg, imp, train_mask)
    calib_mask = imp["day"] == 12
    x_calib = gbdt_row_features(world, agg, imp, calib_mask)
    gbdt = HistGradientBoostingClassifier(
        max_iter=200, max_depth=6, learning_rate=0.05, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=False, random_state=0,
    )
    gbdt.fit(x_train, imp["click"][train_mask])
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(gbdt.predict_proba(x_calib)[:, 1], imp["click"][calib_mask])
    calib = (iso.X_thresholds_, iso.y_thresholds_)
    test_mask = imp["day"] == 13
    x_test = gbdt_row_features(world, agg, imp, test_mask)
    gbdt_auc = float(roc_auc_score(imp["click"][test_mask], gbdt.predict_proba(x_test)[:, 1]))

    # End-to-end: same requests, three candidate sets, GBDT plus auction.
    n_req = 10_000
    users = rng.integers(0, world.n_users, size=n_req)
    hours = rng.integers(0, 24, size=n_req)
    retrieved_all, _ = index.search(user_emb[users], k=100)
    random_cand = rng.integers(0, world.n_ads, size=(n_req, 20))
    uniforms = rng.random((n_req, N_SLOTS))
    arms = {
        "random_20": simulate_arm(world, agg, gbdt, calib, users, hours, random_cand, uniforms),
        "retrieved_20": simulate_arm(world, agg, gbdt, calib, users, hours, retrieved_all[:, :20], uniforms),
        "retrieved_100": simulate_arm(world, agg, gbdt, calib, users, hours, retrieved_all, uniforms),
    }
    base = arms["random_20"]
    for arm in arms.values():
        arm["clicks_delta_vs_random_20_pct"] = float(
            (arm["clicks_per_1000_requests"] / base["clicks_per_1000_requests"] - 1) * 100)
        arm["revenue_delta_vs_random_20_pct"] = float(
            (arm["revenue_per_1000_requests"] / base["revenue_per_1000_requests"] - 1) * 100)

    return {
        "note": "simulated marketplace, exact brute-force search labelled exact, "
                "2,000-ad inventory so no approximate index is needed or claimed",
        "seed": 7,
        "n_users": world.n_users,
        "n_ads": world.n_ads,
        "training": {
            "positive_clicked_pairs_days_7_11": int(click_mask.sum()),
            "epochs": 30,
            "loss_first_epoch": history[0],
            "loss_last_epoch": history[-1],
            "train_seconds": train_seconds,
            "negatives": "in-batch, logQ correction from training-period exposure share",
        },
        "search": {
            "kind": "exact brute force inner product, not approximate",
            "index_build_seconds": build_seconds,
            "index_size_bytes": index.size_bytes,
            "query_latency_ms_k100": {
                "p50": float(np.percentile(latencies, 50)),
                "p99": float(np.percentile(latencies, 99)),
            },
        },
        "recall_vs_true_ctr_oracle": {
            "sample_users": len(sample_users),
            "oracle": "top-K by true CTR at slot 0, hour 12",
            **recall,
            "oracle_top10_captured_in_retrieved_100": oracle_top10_capture,
            "random_baseline_recall_at_100": 100 / world.n_ads,
        },
        "gbdt_reranker": {"day13_auc": gbdt_auc, "train_rows_days_7_11": int(train_mask.sum())},
        "end_to_end_day14_simulation": {"requests": n_req, "arms": arms},
    }


def main() -> None:
    report = build_report()
    out = ROOT / "reports" / "retrieval.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
