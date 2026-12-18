import numpy as np
import pytest

from adrank.sequential import (
    always_valid_pvalue,
    confidence_sequence,
    sequential_test,
    simulate_peeking,
)


def test_pvalue_is_one_at_zero_effect():
    assert always_valid_pvalue(0.0, var=1e-6, tau=0.005) == 1.0


def test_pvalue_falls_as_evidence_grows():
    weak = always_valid_pvalue(0.005, var=1e-5, tau=0.005)
    strong = always_valid_pvalue(0.005, var=1e-6, tau=0.005)
    assert strong < weak < 1.0
    # Same standard error, larger effect: smaller p-value.
    assert always_valid_pvalue(0.01, var=1e-6, tau=0.005) < strong


def test_confidence_sequence_inverts_the_test():
    # At the boundary of the sequence, the mSPRT against that null value
    # rejects at exactly alpha.
    delta, var, tau, alpha = 0.004, 2e-6, 0.005, 0.05
    low, high = confidence_sequence(delta, var, tau, alpha)
    assert low < delta < high
    assert always_valid_pvalue(delta - high, var, tau) == pytest.approx(alpha, rel=1e-9)
    assert always_valid_pvalue(delta - low, var, tau) == pytest.approx(alpha, rel=1e-9)


def test_confidence_sequence_is_wider_than_fixed_horizon_and_shrinks():
    delta, tau = 0.0, 0.005
    low, high = confidence_sequence(delta, var=2e-6, tau=tau)
    naive_half = 1.96 * np.sqrt(2e-6)
    assert (high - low) / 2 > naive_half
    low_small, high_small = confidence_sequence(delta, var=2e-7, tau=tau)
    assert high_small - low_small < high - low


def test_sequential_test_detects_a_large_effect_only():
    rng = np.random.default_rng(0)
    control = (rng.random(20_000) < 0.05).astype(float)
    same = (rng.random(20_000) < 0.05).astype(float)
    better = (rng.random(20_000) < 0.07).astype(float)
    null = sequential_test(control, same, tau=0.005)
    effect = sequential_test(control, better, tau=0.005)
    assert null["cs_low"] < 0 < null["cs_high"]
    assert effect["always_valid_p"] < 0.05
    assert effect["cs_low"] > 0


def test_peeking_inflates_naive_false_positives_but_not_always_valid():
    out = simulate_peeking(0.05, 0.05, n_sims=2_000, batch_per_arm=1_000, n_looks=50, seed=7)
    # Reading only the final look keeps the naive rate near alpha.
    assert out["naive_final_look_only"]["rejection_rate"] < 0.08
    # Peeking after every batch breaks it.
    assert out["naive_peeking"]["rejection_rate"] > 0.20
    # The always-valid rule controls it at alpha, with room to spare.
    assert out["always_valid"]["rejection_rate"] <= 0.05
    # The confidence sequence covers the true effect (0) at every look.
    assert out["cs_coverage_all_looks"] >= 0.95


def test_always_valid_has_power_and_stops_early_under_an_effect():
    out = simulate_peeking(0.05, 0.055, n_sims=2_000, batch_per_arm=1_000, n_looks=50, seed=7)
    assert out["always_valid"]["rejection_rate"] > 0.6
    assert out["always_valid"]["median_stop_n_per_arm"] < out["max_n_per_arm"]
    assert out["cs_coverage_all_looks"] >= 0.95
    # The price: a wider interval than the fixed-horizon one at the same n.
    assert out["final_width_ratio"] > 1.2


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        always_valid_pvalue(0.01, var=1e-6, tau=0.0)
    with pytest.raises(ValueError):
        confidence_sequence(0.0, var=1e-6, tau=0.005, alpha=1.0)
    with pytest.raises(ValueError):
        simulate_peeking(0.0, 0.05)
