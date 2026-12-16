"""Measure end-to-end latency of the /rank endpoint.

Each request carries 20 candidate ads, so the timing covers request parsing, feature
lookups, model scoring, and the auction. Run the pipeline first so artifacts exist.

Usage:  python scripts/benchmark_serving.py [--requests 2000]
"""
from __future__ import annotations

import argparse
import sys
import json
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank import world
from adrank.serving import create_app

ROOT = Path(__file__).resolve().parents[1]


def main(n_requests: int) -> dict:
    w = world.make_world()
    client = TestClient(create_app(ROOT / "artifacts"))
    rng = np.random.default_rng(5)
    times, service_ms = [], []
    for i in range(n_requests + 100):
        user = int(rng.integers(0, w.n_users))
        ads = rng.integers(0, w.n_ads, size=20)
        body = {
            "user_id": user,
            "hour": int(rng.integers(0, 24)),
            "device": str(world.DEVICES[w.user_device[user]]),
            "candidates": [
                {"ad_id": int(a), "advertiser_id": int(w.ad_advertiser[a]), "category": int(w.ad_category[a]), "bid": float(w.ad_bid[a])}
                for a in ads
            ],
        }
        start = time.perf_counter()
        resp = client.post("/rank", json=body)
        elapsed = (time.perf_counter() - start) * 1000
        if i >= 100:  # skip warmup
            times.append(elapsed)
            service_ms.append(resp.json()["latency_ms"])
    result = {
        "requests": n_requests,
        "candidates_per_request": 20,
        "end_to_end_ms": {"p50": float(np.percentile(times, 50)), "p99": float(np.percentile(times, 99))},
        "ranking_only_ms": {"p50": float(np.percentile(service_ms, 50)), "p99": float(np.percentile(service_ms, 99))},
    }
    (ROOT / "reports" / "serving_benchmark.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=2000)
    print(json.dumps(main(parser.parse_args().requests), indent=2))
