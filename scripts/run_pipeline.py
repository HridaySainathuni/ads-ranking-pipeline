"""Run the full pipeline end to end and write the results report.

Steps: simulate logs, build Spark features, train both click models, export ONNX
models, build the online feature store, then run the simulated A/B test.

Usage:  python scripts/run_pipeline.py [--small]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank import experiment, features, models, onnx_export, world
from adrank.feature_store import FeatureStore
from adrank.metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("pipeline")

TRAIN_DAYS = range(7, 12)   # days 0-6 only warm up the 7-day aggregates
CALIB_DAY = 12
TEST_DAY = 13
SERVE_DAY = 14              # the experiment runs on the day after the logs end


def to_sorted_pandas(sdf) -> pd.DataFrame:
    """Spark does not guarantee row order. Sorting makes model training reproducible."""
    return sdf.toPandas().sort_values(["day", "request_id", "slot"]).reset_index(drop=True)


def step(name: str):
    class Timer:
        def __enter__(self):
            log.info("%s ...", name)
            self.start = time.perf_counter()

        def __exit__(self, *exc):
            log.info("%s done in %.1fs", name, time.perf_counter() - self.start)

    return Timer()


def main(small: bool) -> dict:
    data_dir, art_dir, report_dir = ROOT / "data", ROOT / "artifacts", ROOT / "reports"
    for d in (data_dir, art_dir / "feature_store", report_dir):
        d.mkdir(parents=True, exist_ok=True)
    requests_per_day = 2_000 if small else 14_000
    n_users = 4_000 if small else 20_000

    with step("simulate impression logs"):
        w = world.make_world(n_users=n_users)
        logs = pd.DataFrame(world.log_impressions(w, requests_per_day=requests_per_day))
        logs.to_parquet(data_dir / "impressions.parquet", index=False)
        pd.DataFrame(world.log_content_views(w)).to_parquet(data_dir / "content_views.parquet", index=False)

    spark = features.spark_session()
    spark.sparkContext.setLogLevel("ERROR")
    with step("build point-in-time features in Spark"):
        imps = spark.read.parquet(str(data_dir / "impressions.parquet"))
        views = spark.read.parquet(str(data_dir / "content_views.parquet"))
        feats = features.build_features(imps, views).where(f"day >= {min(TRAIN_DAYS)}")
        feats.write.mode("overwrite").parquet(str(data_dir / "features.parquet"))
        feats = spark.read.parquet(str(data_dir / "features.parquet")).cache()

    train_sdf = feats.where(f"day <= {max(TRAIN_DAYS)}")
    test_sdf = feats.where(f"day = {TEST_DAY}")
    with step("train Spark ML logistic regression"):
        lr = models.train_spark_lr(train_sdf)
        test_pdf = to_sorted_pandas(test_sdf)
        lr_labels, lr_pred = models.predict_spark_lr(lr, test_sdf)

    with step("train gradient-boosted trees"):
        train_pdf = to_sorted_pandas(train_sdf)
        calib_pdf = to_sorted_pandas(feats.where(f"day = {CALIB_DAY}"))
        server = models.train_gbdt(train_pdf, calib_pdf, n_trees=200, max_depth=6)
        mobile = models.train_gbdt(train_pdf, calib_pdf, n_trees=40, max_depth=4)

    y = test_pdf["click"].to_numpy()
    true_p = world.true_ctr(w, test_pdf["user_id"].to_numpy(), test_pdf["ad_id"].to_numpy(), test_pdf["hour"].to_numpy(), test_pdf["slot"].to_numpy())
    offline = {
        "true_click_probability": summarize(y, true_p),
        "historical_ad_ctr": summarize(y, test_pdf["ad_ctr_7d"].to_numpy()),
        "spark_logistic_regression": summarize(lr_labels, lr_pred),
        "gbdt_server": summarize(y, server.predict(test_pdf)),
        "gbdt_mobile": summarize(y, mobile.predict(test_pdf)),
    }

    with step("build online feature store"):
        tables = features.latest_feature_store(imps, views, as_of_day=SERVE_DAY)
        for name, sdf in tables.items():
            sdf.toPandas().to_parquet(art_dir / "feature_store" / f"{name}.parquet", index=False)
    spark.stop()

    with step("export ONNX models and benchmark"):
        X_test = test_pdf[features.FEATURE_COLUMNS].to_numpy()
        deploy = {}
        for name, m in (("server", server), ("mobile", mobile)):
            path = onnx_export.export(m, art_dir / f"{name}_model.onnx")
            onnx_model = onnx_export.OnnxClickModel(path)
            parity = float(np.abs(onnx_model.predict(X_test) - m.predict(test_pdf)).max())
            deploy[name] = {
                "trees": m.gbdt.n_iter_,
                "max_depth": m.gbdt.max_depth,
                "size_kb": round(path.stat().st_size / 1024, 1),
                "max_abs_diff_vs_sklearn": parity,
                "latency_1_row": onnx_export.benchmark(onnx_model, X_test, batch=1),
                "latency_20_rows": onnx_export.benchmark(onnx_model, X_test, batch=20),
            }

    with step("run simulated A/B test"):
        store = FeatureStore.load(art_dir / "feature_store")
        served = onnx_export.OnnxClickModel(art_dir / "server_model.onnx")
        views_pdf = pd.read_parquet(data_dir / "content_views.parquet")
        pre = views_pdf[views_pdf["day"] >= SERVE_DAY - features.WINDOW_DAYS].groupby("user_id").size()
        n_req = 12_000 if small else 60_000
        ab = experiment.analyze(experiment.simulate(w, store, lambda f: served.predict(f.to_numpy()), pre, n_requests=n_req))
        aa = experiment.analyze(experiment.simulate(w, store, None, pre, n_requests=n_req, aa=True))

    results = {
        "data": {"users": n_users, "ads": w.n_ads, "impressions": int(len(logs)), "ctr": float(logs["click"].mean())},
        "offline": offline,
        "deployment": deploy,
        "ab_test": ab,
        "aa_test": aa,
    }
    (report_dir / "results.json").write_text(json.dumps(results, indent=2))
    log.info("wrote %s", report_dir / "results.json")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", action="store_true", help="smaller world for a quick run")
    main(parser.parse_args().small)
