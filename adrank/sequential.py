"""Always-valid sequential A/B testing: peek without inflating false positives.

The fixed-horizon analysis in adrank/experiment.py is only valid if the test
is read once, at the sample size planned in advance. In practice experiment
dashboards are checked daily, and stopping as soon as a naive p-value crosses
0.05 turns a 5% false-positive rate into 20-40%, depending on how often you
look. bench/sequential_peeking.py measures that on simulated data.

This module implements the mixture sequential probability ratio test (mSPRT,
Robbins 1970; Johari, Koomen, Leonardi and Walsh 2017, "Peeking at A/B
tests"). For an estimated effect delta with sampling variance V, and a normal
mixing distribution with variance tau^2 for the effect under the alternative,
the likelihood ratio against delta = 0 is

    Lambda = sqrt(V / (V + tau^2))
             * exp(delta^2 * tau^2 / (2 * V * (V + tau^2)))

and p = min(1, 1 / Lambda) is an always-valid p-value: the probability that
it ever falls to alpha or below, at any look, is at most alpha under the
null. Inverting the test over candidate null values gives a confidence
sequence, an interval that contains the true effect at every look
simultaneously with probability at least 1 - alpha.

Two honest caveats. First, tau is a tuning choice, the prior scale of the
effect: pick it before looking at the data, near the smallest effect worth
detecting. It changes power and interval width, not validity. Second, V here
is the plug-in variance of a difference in means, so the guarantee is the
usual normal approximation, exact for normal data with known variance and
asymptotic otherwise. The price of always-valid inference is width: the
confidence sequence is wider than a fixed-horizon 95% interval at the same
sample size, and the simulation reports by how much.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _check(tau: float, alpha: float) -> None:
    if tau <= 0:
        raise ValueError("tau must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")


def always_valid_pvalue(delta, var, tau: float):
    """Always-valid (mSPRT) p-value for H0: true effect = 0.

    delta is the estimated effect and var its sampling variance. Both may be
    arrays, which is how the peeking simulation evaluates every look at once.
    Rejecting the first time this drops to alpha or below keeps the
    false-positive rate at alpha no matter how often the test is peeked at.
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    delta = np.asarray(delta, dtype=float)
    var = np.asarray(var, dtype=float)
    if np.any(var <= 0):
        raise ValueError("var must be positive")
    tau2 = tau**2
    log_lambda = 0.5 * np.log(var / (var + tau2)) + delta**2 * tau2 / (2 * var * (var + tau2))
    p = np.where(log_lambda <= 0, 1.0, np.exp(-np.maximum(log_lambda, 0)))
    return float(p) if p.ndim == 0 else p


def confidence_sequence(delta, var, tau: float, alpha: float = 0.05):
    """(1 - alpha) confidence sequence for the effect, by inverting the mSPRT.

    Returns (low, high). Unlike a fixed-horizon interval, this interval can be
    read at every look: the true effect stays inside it at all looks at once
    with probability at least 1 - alpha (under the normal approximation).
    """
    _check(tau, alpha)
    delta = np.asarray(delta, dtype=float)
    var = np.asarray(var, dtype=float)
    if np.any(var <= 0):
        raise ValueError("var must be positive")
    tau2 = tau**2
    half = np.sqrt(
        2 * var * (var + tau2) / tau2 * (np.log(1 / alpha) + 0.5 * np.log1p(tau2 / var))
    )
    low, high = delta - half, delta + half
    if low.ndim == 0:
        return float(low), float(high)
    return low, high


def sequential_test(control: np.ndarray, treatment: np.ndarray, tau: float, alpha: float = 0.05) -> dict:
    """Always-valid test of the difference in per-user means, read at one look.

    Safe to call after every batch of users arrives and to stop the first time
    always_valid_p <= alpha. The naive fixed-horizon p-value and interval are
    returned alongside, for contrast: they are only valid at a single
    pre-planned read.
    """
    _check(tau, alpha)
    control = np.asarray(control, dtype=float)
    treatment = np.asarray(treatment, dtype=float)
    if len(control) < 2 or len(treatment) < 2:
        raise ValueError("need at least 2 observations per arm")
    delta = float(treatment.mean() - control.mean())
    var = float(treatment.var(ddof=1) / len(treatment) + control.var(ddof=1) / len(control))
    cs_low, cs_high = confidence_sequence(delta, var, tau, alpha)
    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    return {
        "delta": delta,
        "se": float(np.sqrt(var)),
        "always_valid_p": always_valid_pvalue(delta, var, tau),
        "cs_low": cs_low,
        "cs_high": cs_high,
        "naive_p": float(2 * stats.norm.sf(abs(delta) / np.sqrt(var))),
        "naive_ci_low": delta - z_crit * np.sqrt(var),
        "naive_ci_high": delta + z_crit * np.sqrt(var),
        "n_control": int(len(control)),
        "n_treatment": int(len(treatment)),
    }


def simulate_peeking(
    p_control: float,
    p_treatment: float,
    tau: float = 0.005,
    alpha: float = 0.05,
    n_sims: int = 4_000,
    batch_per_arm: int = 1_000,
    n_looks: int = 50,
    seed: int = 7,
) -> dict:
    """Simulate peeking at a two-arm Bernoulli test after every batch.

    Each observation is one user who clicks with probability p_control or
    p_treatment (the simulated marketplace in adrank/world.py has a control
    CTR near 5%). Both rules stop at the first look where their p-value is at
    most alpha: the naive repeated z-test, and the always-valid mSPRT. Under
    the null (p_treatment == p_control) the rejection rates are false-positive
    rates; under an effect they are power, with the median stopping sample
    size among the runs that reject.
    """
    _check(tau, alpha)
    if not (0 < p_control < 1 and 0 < p_treatment < 1):
        raise ValueError("click probabilities must be between 0 and 1")
    rng = np.random.default_rng(seed)
    clicks_c = np.cumsum(rng.binomial(batch_per_arm, p_control, size=(n_sims, n_looks)), axis=1)
    clicks_t = np.cumsum(rng.binomial(batch_per_arm, p_treatment, size=(n_sims, n_looks)), axis=1)
    n = batch_per_arm * np.arange(1, n_looks + 1)
    rate_c, rate_t = clicks_c / n, clicks_t / n
    delta = rate_t - rate_c
    var = rate_c * (1 - rate_c) / n + rate_t * (1 - rate_t) / n

    z_crit = float(stats.norm.ppf(1 - alpha / 2))
    naive_reject = np.abs(delta) / np.sqrt(var) > z_crit
    seq_reject = always_valid_pvalue(delta, var, tau) <= alpha

    def summarize(reject: np.ndarray) -> dict:
        ever = reject.any(axis=1)
        first = np.argmax(reject, axis=1)
        return {
            "rejection_rate": float(ever.mean()),
            "median_stop_n_per_arm": float(np.median(n[first[ever]])) if ever.any() else None,
        }

    cs_low, cs_high = confidence_sequence(delta, var, tau, alpha)
    true_delta = p_treatment - p_control
    covered_all_looks = ((cs_low <= true_delta) & (true_delta <= cs_high)).all(axis=1)
    naive_half = z_crit * np.sqrt(var[:, -1])
    cs_half = (cs_high[:, -1] - cs_low[:, -1]) / 2
    return {
        "p_control": p_control,
        "p_treatment": p_treatment,
        "true_delta": true_delta,
        "tau": tau,
        "alpha": alpha,
        "n_sims": n_sims,
        "batch_per_arm": batch_per_arm,
        "n_looks": n_looks,
        "max_n_per_arm": int(n[-1]),
        "naive_peeking": summarize(naive_reject),
        "naive_final_look_only": {"rejection_rate": float(naive_reject[:, -1].mean())},
        "always_valid": summarize(seq_reject),
        "cs_coverage_all_looks": float(covered_all_looks.mean()),
        "final_cs_half_width": float(cs_half.mean()),
        "final_naive_ci_half_width": float(naive_half.mean()),
        "final_width_ratio": float((cs_half / naive_half).mean()),
    }
