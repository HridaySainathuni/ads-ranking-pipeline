"""Load test the /rank endpoint under concurrent clients.

Each request carries 20 candidate ads. Reports throughput, p50/p95/p99
latency, and error rate at 1/8/32/64 concurrent clients. Simulated
marketplace data, in-process TestClient, so numbers measure the service
code path, not network or production traffic.

Usage: python bench/load_serving.py [--requests-per-level 400]
Writes reports/load_serving.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank import world
from adrank.serving import create_app

ROOT = Path(__file__).resolve().parents[1]


def percentile(values, q):
    return float(np.percentile(values, q)) if values else 0.0


def summarize(latencies_ms, errors, wall_seconds):
    total = len(latencies_ms) + errors
    return {
        "requests": total,
        "errors": errors,
        "error_rate": errors / total if total else 0.0,
        "throughput_rps": total / wall_seconds if wall_seconds else 0.0,
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "p99_ms": percentile(latencies_ms, 99),
    }


def run_level(app, w, clients, n_requests, seed=7):
    rng = np.random.default_rng(seed)
    bodies = []
    for _ in range(n_requests):
        user = int(rng.integers(0, w.n_users))
        ads = rng.integers(0, w.n_ads, size=20)
        bodies.append({
            "user_id": user,
            "hour": int(rng.integers(0, 24)),
            "device": str(world.DEVICES[w.user_device[user]]),
            "candidates": [
                {"ad_id": int(a), "advertiser_id": int(w.ad_advertiser[a]),
                 "category": int(w.ad_category[a]), "bid": float(w.ad_bid[a])}
                for a in ads
            ],
        })

    def one(body):
        client = TestClient(app)
        start = time.perf_counter()
        try:
            resp = client.post("/rank", json=body)
            elapsed = (time.perf_counter() - start) * 1000
            return elapsed, resp.status_code != 200
        except Exception:
            return (time.perf_counter() - start) * 1000, True

    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        results = list(pool.map(one, bodies))
    wall = time.perf_counter() - start
    latencies = [ms for ms, err in results if not err]
    errors = sum(1 for _, err in results if err)
    return summarize(latencies, errors, wall)


def main(n_requests):
    w = world.make_world()
    app = create_app(ROOT / "artifacts")
    levels = {}
    for clients in (1, 8, 32, 64):
        levels[str(clients)] = run_level(app, w, clients, n_requests)
        print(clients, levels[str(clients)])
    result = {"candidates_per_request": 20, "clients": levels,
              "note": "simulated marketplace, in-process client"}
    (ROOT / "reports" / "load_serving.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests-per-level", type=int, default=400)
    main(parser.parse_args().requests_per_level)
