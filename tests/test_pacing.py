import numpy as np

from adrank.auction import run_auction
from adrank.pacing import (
    MAX_MULTIPLIER,
    MIN_MULTIPLIER,
    BudgetPacer,
    run_paced_auction,
    simulate_day,
    target_spend_fraction,
    traffic_weights,
)
from adrank.world import make_world


def test_traffic_weights_and_target_curve():
    weights = traffic_weights()
    assert weights.shape == (24,)
    assert np.isclose(weights.sum(), 1.0)
    assert weights[20] > weights[4]  # evening peak, early-morning trough
    assert target_spend_fraction(0.0) == 0.0
    assert target_spend_fraction(1.0) == 1.0
    fractions = [target_spend_fraction(h / 24) for h in range(25)]
    assert np.all(np.diff(fractions) >= 0)
    # Traffic-weighted: less than half the target spend lands by noon.
    assert target_spend_fraction(0.5) < 0.5


def test_multiplier_falls_when_ahead_and_rises_when_behind():
    pacer = BudgetPacer(budgets=np.array([100.0, 100.0]), gain=4.0)
    pacer.spent[:] = [90.0, 0.0]  # advertiser 0 way ahead at midday, 1 behind
    pacer.multiplier[:] = [1.0, 0.5]
    pacer.update(0.5)
    assert pacer.multiplier[0] < 1.0
    assert pacer.multiplier[1] > 0.5
    assert np.all(pacer.multiplier >= MIN_MULTIPLIER)
    assert np.all(pacer.multiplier <= MAX_MULTIPLIER)


def test_multiplier_never_exceeds_one_so_bids_only_shade_down():
    pacer = BudgetPacer(budgets=np.array([100.0]), gain=50.0)
    for fraction in np.linspace(0, 1, 25):
        pacer.update(float(fraction))
        assert pacer.multiplier[0] <= 1.0
    bids = np.array([2.0, 3.0])
    assert np.all(pacer.effective_bids(bids, np.array([0, 0])) <= bids)


def test_charge_is_capped_at_remaining_budget():
    pacer = BudgetPacer(budgets=np.array([10.0]))
    assert pacer.charge(0, 7.0) == 7.0
    assert pacer.charge(0, 7.0) == 3.0  # capped, budget never exceeded
    assert pacer.spent[0] == 10.0
    assert pacer.charge(0, 1.0) == 0.0


def test_exhausted_advertiser_wins_nothing():
    pacer = BudgetPacer(budgets=np.array([0.0, 100.0]), gain=4.0)
    pctr = np.array([0.50, 0.01, 0.02])
    bid = np.array([10.0, 1.0, 1.0])
    advertisers = np.array([0, 1, 1])
    winners, prices = run_paced_auction(pctr, bid, advertisers, pacer, n_slots=3)
    assert 0 not in winners
    assert np.all(prices <= bid[winners] + 1e-12)


def test_unpaced_auction_results_unchanged():
    rng = np.random.default_rng(3)
    pctr, bid = rng.uniform(0.01, 0.2, 20), rng.uniform(0.1, 5, 20)
    advertisers = rng.integers(0, 5, 20)
    pacer = BudgetPacer(budgets=np.full(5, 1e9), gain=0.0)
    pacer.update(0.5)  # gain 0: no shading
    winners, prices = run_paced_auction(pctr, bid, advertisers, pacer, n_slots=3)
    expected_winners, expected_prices = run_auction(pctr, bid, n_slots=3)
    assert np.array_equal(winners, expected_winners)
    assert np.allclose(prices, expected_prices)


def _fixture_budgets(world, total_requests=12_000):
    """Budgets at 55% of a pilot unpaced day's spend, so most bind."""
    pilot = simulate_day(world, budgets=np.full(200, np.inf), gain=0.0,
                         total_requests=total_requests, seed=101)
    budgets = 0.55 * pilot.spent_by_advertiser
    floor = np.percentile(budgets[budgets > 0], 25)
    return np.maximum(budgets, floor)


def test_simulated_day_never_exceeds_budget_and_pacing_smooths_spend():
    world = make_world(n_users=5_000, n_ads=1_000, n_advertisers=200, seed=7)
    budgets = _fixture_budgets(world)
    unpaced = simulate_day(world, budgets=budgets, gain=0.0, total_requests=12_000, seed=29)
    paced = simulate_day(world, budgets=budgets, gain=6.0, total_requests=12_000, seed=29)

    for result in (unpaced, paced):
        assert np.all(result.spent_by_advertiser <= budgets + 1e-9)

    # Smoothness on the fixture: pacing cuts the coefficient of variation of
    # hourly spend share relative to the traffic-weighted target share, and
    # budgets exhaust later (median over advertisers that exhaust).
    weights = traffic_weights()
    def share_cv(result):
        share = result.spent_by_hour / result.total_spend
        return float(np.std(share / weights) / np.mean(share / weights))

    assert share_cv(paced) < share_cv(unpaced)
    assert np.nanmedian(paced.exhaustion_hour) > np.nanmedian(unpaced.exhaustion_hour)
    # Pacing does not give up most of the day's clicks to smooth spend.
    assert paced.total_clicks > 0.8 * unpaced.total_clicks
