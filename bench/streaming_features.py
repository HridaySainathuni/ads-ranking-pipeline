"""Streaming decayed features: update latency, batch parity, staleness.

Simulates a 7-day impression stream (200,000 events, 20,000 users, 2,000
ads) and feeds it through adrank/streaming.py one event at a time.

- Update latency: timed in chunks of 1,000 updates, reported per event.
  Chunk timing understates per-call overhead variance, so read p99 as a
  chunk average, not a single-update tail.
- Parity: at each day boundary, the streaming snapshot is compared with
  batch_point_in_time recomputed from the raw log (events before the
  boundary only). Any disagreement is a bug, not noise.
- Staleness: at the end of day 7, age of the newest event in each entity's
  feature, streaming versus a daily batch snapshot taken at the start of
  day 7 (the freshest a once-a-day pipeline can be at that moment, before
  it ages another day). Batch age uses each entity's last event before the
  snapshot; entities first seen after the snapshot have no batch feature
  and are counted separately.

Usage: python bench/streaming_features.py [--events 200000]
Writes reports/streaming_features.json. All data is simulated.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank.streaming import (
    AGGREGATE_PREFIXES,
    DEFAULT_HALF_LIFE_SECONDS,
    PRIOR_IMPS,
    StreamingFeatures,
    batch_point_in_time,
    consistency,
    simulate_stream,
    staleness_summary,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 11
DAYS = 7.0
CHUNK = 1_000


def _batch_snapshot_ages(events, snapshot_ts: float, query_ts: float) -> dict[str, dict]:
    """Staleness of a batch snapshot taken at snapshot_ts, read at query_ts."""
    last_before: dict[str, dict[object, float]] = {p: {} for p in AGGREGATE_PREFIXES}
    seen_after: dict[str, set] = {p: set() for p in AGGREGATE_PREFIXES}
    for event in events:
        keys = (
            ("user", event.user_id),
            ("ad", event.ad_id),
            ("advertiser", event.advertiser_id),
            ("user_cat", (event.user_id, event.category)),
        )
        for prefix, key in keys:
            if event.ts < snapshot_ts:
                last_before[prefix][key] = max(event.ts, last_before[prefix].get(key, event.ts))
            else:
                seen_after[prefix].add(key)
    out = {}
    for prefix in AGGREGATE_PREFIXES:
        ages = [query_ts - ts for ts in last_before[prefix].values()]
        summary = staleness_summary(ages)
        summary["entities_missing_from_snapshot"] = len(seen_after[prefix] - last_before[prefix].keys())
        out[prefix] = summary
    return out


def build_report(n_events: int = 200_000) -> dict:
    events = simulate_stream(n_events=n_events, days=DAYS, seed=SEED)
    global_ctr = sum(e.click for e in events) / len(events)
    stream = StreamingFeatures(global_ctr)

    chunk_seconds = []
    parity_by_day = []
    next_boundary = 86400.0
    applied = 0
    for start in range(0, len(events), CHUNK):
        chunk = events[start:start + CHUNK]
        chunk_started = time.perf_counter()
        for event in chunk:
            stream.update(event)
        chunk_seconds.append(time.perf_counter() - chunk_started)
        applied += len(chunk)
        # Day-boundary parity uses only events before the boundary, so check
        # against a fresh replay up to the boundary if the chunk crossed it.
        while next_boundary <= DAYS * 86400.0 and applied < len(events) and events[applied].ts >= next_boundary:
            before = [e for e in events[:applied] if e.ts < next_boundary]
            replay = StreamingFeatures(global_ctr)
            for event in before:
                replay.update(event)
            batch = batch_point_in_time(before, at_ts=next_boundary, global_ctr=global_ctr)
            parity_by_day.append({"day": int(next_boundary // 86400), **consistency(replay.snapshot(next_boundary), batch)})
            next_boundary += 86400.0
    # Update-only time; parity replays above are excluded.
    total_seconds = sum(chunk_seconds)

    query_ts = DAYS * 86400.0
    final_batch = batch_point_in_time(events, at_ts=query_ts, global_ctr=global_ctr)
    final_parity = consistency(stream.snapshot(query_ts), final_batch)

    per_event_us = np.asarray(chunk_seconds) / CHUNK * 1e6
    return {
        "note": "simulated impression stream, click labels arrive with the event, no delayed labels",
        "seed": SEED,
        "events": len(events),
        "days": DAYS,
        "global_ctr": global_ctr,
        "half_life_hours": DEFAULT_HALF_LIFE_SECONDS / 3600.0,
        "prior_imps": PRIOR_IMPS,
        "update_latency_us_per_event": {
            "method": f"chunk timing, {CHUNK} updates per chunk, divided by chunk size",
            "p50": float(np.percentile(per_event_us, 50)),
            "p95": float(np.percentile(per_event_us, 95)),
            "p99": float(np.percentile(per_event_us, 99)),
            "mean": float(per_event_us.mean()),
        },
        "throughput_events_per_second": len(events) / total_seconds,
        "parity_by_day_boundary": parity_by_day,
        "parity_final": final_parity,
        "staleness_at_query": {
            "query_day": DAYS,
            "streaming": stream.staleness(query_ts),
            "daily_batch_snapshot_at_day_6_start": _batch_snapshot_ages(events, 6 * 86400.0, query_ts),
        },
    }


def main(n_events: int) -> dict:
    report = build_report(n_events)
    lat = report["update_latency_us_per_event"]
    print("events", report["events"], "global_ctr", round(report["global_ctr"], 4))
    print("update us/event p50", round(lat["p50"], 2), "p95", round(lat["p95"], 2), "p99", round(lat["p99"], 2))
    print("throughput events/s", round(report["throughput_events_per_second"]))
    for day in report["parity_by_day_boundary"]:
        print("parity day", day["day"], "entities", day["entities_compared"],
              "ctr_err_max", f"{day['ctr_abs_err_max']:.3e}", "log_imps_err_max", f"{day['log_imps_abs_err_max']:.3e}")
    final = report["parity_final"]
    print("parity final entities", final["entities_compared"],
          "ctr_err_max", f"{final['ctr_abs_err_max']:.3e}")
    for prefix in AGGREGATE_PREFIXES:
        s = report["staleness_at_query"]["streaming"][prefix]
        b = report["staleness_at_query"]["daily_batch_snapshot_at_day_6_start"][prefix]
        print("staleness", prefix,
              "streaming p50/p95 h", round(s["age_p50_hours"], 2), round(s["age_p95_hours"], 2),
              "batch p50/p95 h", round(b["age_p50_hours"], 2), round(b["age_p95_hours"], 2),
              "batch missing", b["entities_missing_from_snapshot"])
    (ROOT / "reports" / "streaming_features.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=200_000)
    main(parser.parse_args().events)
