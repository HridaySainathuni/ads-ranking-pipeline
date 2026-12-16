import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from load_serving import percentile, summarize


def test_percentile_exact():
    values = list(range(1, 101))
    assert percentile(values, 50) == 50.5
    assert percentile(values, 99) == 99.01


def test_summarize_counts_errors():
    out = summarize([1.0, 2.0, 3.0], errors=1, wall_seconds=2.0)
    assert out["requests"] == 4
    assert out["error_rate"] == 0.25
    assert out["throughput_rps"] == 2.0
    assert out["p50_ms"] == 2.0
