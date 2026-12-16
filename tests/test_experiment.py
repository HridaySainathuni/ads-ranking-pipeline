import numpy as np

from adrank.experiment import cuped, lift, ratio_lift, srm_pvalue


def test_lift_finds_no_effect_when_arms_match():
    rng = np.random.default_rng(0)
    out = lift(rng.poisson(2, 5_000).astype(float), rng.poisson(2, 5_000).astype(float))
    assert out["ci_low"] < 0 < out["ci_high"]


def test_lift_detects_a_real_effect():
    rng = np.random.default_rng(0)
    out = lift(rng.poisson(2.0, 5_000).astype(float), rng.poisson(2.3, 5_000).astype(float))
    assert out["ci_low"] > 0 and out["p_value"] < 0.01


def test_ratio_lift_matches_ratio_of_means():
    clicks_c, imps_c = np.array([1.0, 2, 0, 3]), np.array([10.0, 10, 10, 10])
    clicks_t, imps_t = np.array([2.0, 2, 1, 3]), np.array([10.0, 10, 10, 10])
    out = ratio_lift(clicks_c, imps_c, clicks_t, imps_t)
    assert abs(out["relative_lift"] - (0.2 / 0.15 - 1)) < 1e-9


def test_srm_flags_an_uneven_split():
    assert srm_pvalue(5_000, 5_000) > 0.5
    assert srm_pvalue(5_000, 5_400) < 0.001


def test_cuped_reduces_variance_with_a_correlated_covariate():
    rng = np.random.default_rng(0)
    x = rng.normal(size=10_000)
    y = 2 * x + rng.normal(size=10_000)
    adjusted = cuped(y, x)
    assert np.var(adjusted) < 0.3 * np.var(y)
    assert abs(adjusted.mean() - y.mean()) < 1e-9
