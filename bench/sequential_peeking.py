"""Measure what peeking does to a naive A/B test, and what always-valid fixes.

Simulated users click with probability 5% in control (near the simulated
marketplace's control CTR in adrank/world.py). Each run is peeked at after
every batch of users per arm, and both rules stop at the first look where
their p-value is at most 0.05: a naive repeated z-test, and the always-valid
mSPRT in adrank/sequential.py.

Three cuts, all simulated:
- null (no effect) vs a +10% relative effect, peeked every 1,000 users/arm
  up to 50,000/arm: false-positive rate, power, median stopping size,
  confidence-sequence coverage, and interval width vs fixed-horizon.
- peeking frequency under the null: every 5,000, 1,000, or 250 users/arm to
  the same 50,000/arm maximum.
- tau sensitivity: the mSPRT prior effect scale at half, equal to, and twice
  the true effect. Tau moves power and width, not validity.

Usage: python bench/sequential_peeking.py [--sims 4000]
Writes reports/sequential_peeking.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank.sequential import simulate_peeking

ROOT = Path(__file__).resolve().parents[1]
P_CONTROL = 0.05
P_TREATMENT = 0.055  # +10% relative, a realistic ranker effect, not the +72% in the A/B demo
TAU = 0.005
SEED = 7


def build_report(n_sims: int = 4_000) -> dict:
    main = {
        "null": simulate_peeking(P_CONTROL, P_CONTROL, tau=TAU, n_sims=n_sims, seed=SEED),
        "effect": simulate_peeking(P_CONTROL, P_TREATMENT, tau=TAU, n_sims=n_sims, seed=SEED),
    }
    peeking_frequency = {}
    for batch, looks in ((5_000, 10), (1_000, 50), (250, 200)):
        peeking_frequency[str(looks)] = simulate_peeking(
            P_CONTROL, P_CONTROL, tau=TAU, n_sims=n_sims,
            batch_per_arm=batch, n_looks=looks, seed=SEED,
        )
    tau_sensitivity = {}
    for tau in (0.0025, 0.005, 0.01):
        tau_sensitivity[str(tau)] = {
            "null": simulate_peeking(P_CONTROL, P_CONTROL, tau=tau, n_sims=n_sims, seed=SEED),
            "effect": simulate_peeking(P_CONTROL, P_TREATMENT, tau=tau, n_sims=n_sims, seed=SEED),
        }
    return {
        "note": "simulated Bernoulli users, peek after every batch, stop at first p <= alpha",
        "seed": SEED,
        "main": main,
        "peeking_frequency_null": peeking_frequency,
        "tau_sensitivity": tau_sensitivity,
    }


def main(n_sims: int) -> dict:
    report = build_report(n_sims)
    for name, out in report["main"].items():
        print(
            name,
            "naive_peeking", round(out["naive_peeking"]["rejection_rate"], 4),
            "naive_final", round(out["naive_final_look_only"]["rejection_rate"], 4),
            "always_valid", round(out["always_valid"]["rejection_rate"], 4),
            "median_stop", out["always_valid"]["median_stop_n_per_arm"],
            "cs_coverage", round(out["cs_coverage_all_looks"], 4),
            "width_ratio", round(out["final_width_ratio"], 3),
        )
    for looks, out in report["peeking_frequency_null"].items():
        print(
            "looks", looks,
            "naive_peeking", round(out["naive_peeking"]["rejection_rate"], 4),
            "always_valid", round(out["always_valid"]["rejection_rate"], 4),
        )
    (ROOT / "reports" / "sequential_peeking.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sims", type=int, default=4_000)
    main(parser.parse_args().sims)
