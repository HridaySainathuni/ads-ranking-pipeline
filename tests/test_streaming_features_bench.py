import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from streaming_features import build_report


def test_report_parity_and_staleness():
    report = build_report(n_events=30_000)
    assert report["events"] == 30_000
    assert [d["day"] for d in report["parity_by_day_boundary"]] == [1, 2, 3, 4, 5, 6]
    for day in report["parity_by_day_boundary"]:
        assert day["only_in_streaming"] == 0
        assert day["only_in_batch"] == 0
        assert day["ctr_abs_err_max"] < 1e-12
    assert report["parity_final"]["ctr_abs_err_max"] < 1e-12
    assert report["update_latency_us_per_event"]["p50"] > 0
    assert report["throughput_events_per_second"] > 0
    # Streaming features are fresher than a day-old batch snapshot for the
    # high-cardinality aggregates.
    streaming = report["staleness_at_query"]["streaming"]
    batch = report["staleness_at_query"]["daily_batch_snapshot_at_day_6_start"]
    for prefix in ("user", "ad", "user_cat"):
        assert streaming[prefix]["age_p50_hours"] < batch[prefix]["age_p50_hours"]
        assert batch[prefix]["age_p50_hours"] >= 24.0  # snapshot is a day old at query
