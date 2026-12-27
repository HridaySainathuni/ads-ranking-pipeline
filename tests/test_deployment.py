import numpy as np
import pytest

from adrank.assignment import assign_arm
from adrank.auction import run_auction
from adrank.deployment import (
    CANDIDATE,
    CHAMPION,
    DeploymentController,
    canary_bucket,
    disagreement,
    in_canary,
    latency_summary,
)

VERSION = "gbdt-v2"
BID = np.array([2.0, 1.0, 3.0, 0.5, 1.5])
CHAMPION_PCTR = np.array([0.10, 0.20, 0.05, 0.30, 0.08])
CANDIDATE_PCTR = np.array([0.30, 0.05, 0.20, 0.02, 0.25])


def champion_scorer(_features):
    return CHAMPION_PCTR.copy()


def candidate_scorer(_features):
    return CANDIDATE_PCTR.copy()


def rank(controller, user_id=0):
    return controller.rank(user_id, np.zeros((5, 3)), BID, 3, champion_scorer, candidate_scorer)


def test_canary_routing_exact_counts():
    # Exact regression counts for users 0..19999, not just "close to share":
    # a salt or hash change that reshuffles the canary must fail loudly.
    assert sum(in_canary(u, VERSION, 0.01) for u in range(20_000)) == 202
    assert sum(in_canary(u, VERSION, 0.05) for u in range(20_000)) == 1003
    assert sum(in_canary(u, VERSION, 0.10) for u in range(20_000)) == 2007
    assert sum(in_canary(u, VERSION, 0.50) for u in range(20_000)) == 10014
    assert [round(canary_bucket(u, VERSION), 6) for u in range(5)] == [
        0.360892,
        0.636463,
        0.886121,
        0.676779,
        0.190330,
    ]


def test_canary_routing_is_stable_and_monotone_in_share():
    users = range(5_000)
    assert all(in_canary(u, VERSION, 0.05) == in_canary(u, VERSION, 0.05) for u in users)
    at_5 = {u for u in users if in_canary(u, VERSION, 0.05)}
    at_10 = {u for u in users if in_canary(u, VERSION, 0.10)}
    at_50 = {u for u in users if in_canary(u, VERSION, 0.50)}
    # Ramping the share only adds users; nobody flips back to the champion.
    assert at_5 < at_10 < at_50
    assert not any(in_canary(u, VERSION, 0.0) for u in users)
    assert all(in_canary(u, VERSION, 1.0) for u in users)


def test_canary_membership_is_independent_of_experiment_arm():
    canary = {u for u in range(20_000) if in_canary(u, VERSION, 0.05)}
    treatment = {u for u in range(20_000) if assign_arm(u) == "treatment"}
    # Salted separately from the A/B assignment, so the canary draws from
    # both arms roughly evenly instead of nesting inside one of them.
    assert 0.40 < len(canary & treatment) / len(canary) < 0.60
    # A new candidate version reshuffles membership.
    other = {u for u in range(20_000) if in_canary(u, "gbdt-v3", 0.05)}
    assert len(canary & other) < 0.2 * len(canary)


def test_shadow_scores_without_serving():
    off = rank(DeploymentController(VERSION))
    controller = DeploymentController(VERSION)
    controller.enable_shadow()
    on = rank(controller)
    assert controller.mode == "shadow"
    assert on.served_by == CHAMPION and on.shadow_scored
    # Placements and prices are the champion's, identical with shadow off.
    assert np.array_equal(on.winners, off.winners)
    assert np.allclose(on.prices, off.prices)
    assert np.allclose(on.served_pctr, CHAMPION_PCTR)
    expected_winners, expected_prices = run_auction(CHAMPION_PCTR, BID, 3)
    assert np.array_equal(on.winners, expected_winners)
    assert np.allclose(on.prices, expected_prices)
    # Disagreement is still recorded, and the candidate pass is timed.
    assert on.disagreement is not None and on.candidate_latency_ms is not None
    assert off.disagreement is None and off.candidate_latency_ms is None


def test_canary_serves_candidate_only_to_routed_users():
    controller = DeploymentController(VERSION)
    controller.start_canary(0.05)
    routed = [u for u in range(2_000) if controller.route(u) == CANDIDATE]
    assert routed == [u for u in range(2_000) if in_canary(u, VERSION, 0.05)]
    outcome = rank(controller, routed[0])
    assert outcome.served_by == CANDIDATE and not outcome.shadow_scored
    expected_winners, _ = run_auction(CANDIDATE_PCTR, BID, 3)
    assert np.array_equal(outcome.winners, expected_winners)
    assert np.allclose(outcome.served_pctr, CANDIDATE_PCTR)
    # Champion counterfactual still scored for disagreement.
    assert outcome.disagreement is not None
    champion_user = next(u for u in range(2_000) if controller.route(u) == CHAMPION)
    assert rank(controller, champion_user).served_by == CHAMPION


def test_rollback_switch_returns_everyone_to_champion():
    controller = DeploymentController(VERSION)
    controller.enable_shadow()
    controller.start_canary(1.0)
    assert all(controller.route(u) == CANDIDATE for u in range(100))
    controller.rollback("manual: bad placements in canary")
    assert controller.mode == "rolled_back"
    assert controller.rollback_reason == "manual: bad placements in canary"
    assert all(controller.route(u) == CHAMPION for u in range(100))
    outcome = rank(controller)
    assert outcome.served_by == CHAMPION and not outcome.shadow_scored
    assert outcome.disagreement is None  # shadow stops too, no second pass
    # Only an explicit restart clears the rollback.
    controller.enable_shadow()
    assert controller.mode == "shadow" and controller.rollback_reason is None


def test_health_check_rolls_back_on_calibration_alert():
    controller = DeploymentController(VERSION, min_health_samples=1000)
    controller.start_canary(0.05)
    rng = np.random.default_rng(0)
    # Candidate predicts 2x the observed click rate: ratio near 2, alert band.
    clicks = (rng.random(5_000) < 0.03).astype(float)
    result = controller.check_canary_health(clicks, np.full(5_000, 0.06))
    assert result["status"] == "alert" and result["action"] == "rolled_back"
    assert controller.mode == "rolled_back"
    assert all(controller.route(u) == CHAMPION for u in range(100))


def test_health_check_holds_on_warn_and_small_samples():
    controller = DeploymentController(VERSION, min_health_samples=1000)
    controller.start_canary(0.05)
    rng = np.random.default_rng(1)
    clicks = (rng.random(20_000) < 0.03).astype(float)
    # Ratio near 1.15: warn band, canary keeps running.
    result = controller.check_canary_health(clicks, np.full(20_000, 0.0345))
    assert result["status"] == "warn" and result["action"] == "none"
    assert controller.mode == "canary"
    # Wildly miscalibrated but too few impressions to act on.
    result = controller.check_canary_health(np.zeros(50), np.full(50, 0.5))
    assert result["action"] == "insufficient_data"
    assert controller.mode == "canary"


def test_disagreement_exact_values():
    result = disagreement(CHAMPION_PCTR, CANDIDATE_PCTR, BID, 3)
    diffs = np.abs(CANDIDATE_PCTR - CHAMPION_PCTR)
    assert result["mean_abs_pctr_diff"] == pytest.approx(diffs.mean())
    assert result["max_abs_pctr_diff"] == pytest.approx(0.28)
    assert result["mean_signed_pctr_diff"] == pytest.approx((CANDIDATE_PCTR - CHAMPION_PCTR).mean())
    champion_winners, _ = run_auction(CHAMPION_PCTR, BID, 3)
    candidate_winners, _ = run_auction(CANDIDATE_PCTR, BID, 3)
    expected_overlap = len(set(champion_winners) & set(candidate_winners)) / 3
    assert result["placement_overlap"] == pytest.approx(expected_overlap)
    assert result["top1_agree"] == bool(champion_winners[0] == candidate_winners[0])
    identical = disagreement(CHAMPION_PCTR, CHAMPION_PCTR, BID, 3)
    assert identical["mean_abs_pctr_diff"] == 0.0
    assert identical["placement_overlap"] == 1.0 and identical["top1_agree"]


def test_latency_summary_exact_percentiles():
    result = latency_summary([1.0, 2.0, 3.0, 4.0, 100.0])
    assert result["n"] == 5
    assert result["mean_ms"] == pytest.approx(22.0)
    assert result["p50_ms"] == pytest.approx(3.0)
    assert result["max_ms"] == 100.0
    with pytest.raises(ValueError):
        latency_summary([])


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        in_canary(0, VERSION, 1.5)
    with pytest.raises(ValueError):
        canary_bucket(0, "")
    controller = DeploymentController(VERSION)
    with pytest.raises(ValueError):
        controller.start_canary(0.0)
    with pytest.raises(ValueError):
        controller.rank(0, np.zeros((5, 3)), BID, 3, lambda _x: np.array([0.1, 0.2]), candidate_scorer)
    controller.enable_shadow()
    with pytest.raises(ValueError):
        controller.rank(0, np.zeros((5, 3)), BID, 3, champion_scorer, lambda _x: np.full(5, 1.5))
    with pytest.raises(ValueError):
        disagreement(CHAMPION_PCTR, CANDIDATE_PCTR, BID, 6)
