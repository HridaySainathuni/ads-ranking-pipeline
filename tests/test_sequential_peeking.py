import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

from sequential_peeking import build_report


def test_report_covers_null_effect_frequency_and_tau():
    report = build_report(n_sims=500)
    assert set(report["main"]) == {"null", "effect"}
    assert set(report["peeking_frequency_null"]) == {"10", "50", "200"}
    assert set(report["tau_sensitivity"]) == {"0.0025", "0.005", "0.01"}
    null = report["main"]["null"]
    assert null["naive_peeking"]["rejection_rate"] > null["always_valid"]["rejection_rate"]
    # Every peeking-frequency cut runs to the same maximum sample size.
    for out in report["peeking_frequency_null"].values():
        assert out["max_n_per_arm"] == 50_000
