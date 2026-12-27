"""Advertiser daily budgets and pacing in the simulated marketplace.

Each advertiser has a daily budget. A multiplicative controller shades the
advertiser's bids by a multiplier in [MIN_MULTIPLIER, 1.0] driven by spend so
far versus a target spend curve: ahead of target, the multiplier falls and the
advertiser wins less; behind target, it rises back toward 1.0. The multiplier
never exceeds 1.0, so a shaded bid never exceeds the advertiser's stated max
CPC, and the generalized second price from ``adrank.auction.run_auction`` is
capped at the shaded bid, which is at or below the unshaded bid. An advertiser
whose budget is spent is excluded from the auction entirely (hard stop), and
charges are capped at the remaining budget, so spend never exceeds budget.

The target curve is traffic-weighted, not linear in clock time: the simulated
day has an hour-of-day request curve (evening peak, early-morning trough) and
the target cumulative spend share at any point is the share of the day's
expected requests that have arrived by then. Pacing therefore aims to spend in
proportion to traffic, not to spend the same dollars every hour.

Everything here is simulated. Budgets are an assumption stated wherever they
are set (see ``bench/budget_pacing.py``), not observed advertiser behaviour.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from adrank.auction import run_auction
from adrank.world import N_SLOTS, World, true_ctr

MIN_MULTIPLIER = 0.02
MAX_MULTIPLIER = 1.0


def traffic_weights() -> np.ndarray:
    """Expected share of a day's requests by hour, evening peak.

    An explicit simulated curve: trough in the early morning, a midday
    plateau, and an evening peak near 20:00, peak-to-trough ratio about 2.2.
    Normalized to sum to 1.
    """
    weights = np.array([
        0.68, 0.61, 0.57, 0.55, 0.55, 0.57, 0.63, 0.73,
        0.83, 0.90, 0.95, 1.00, 1.03, 1.00, 0.98, 0.98,
        1.00, 1.05, 1.13, 1.20, 1.23, 1.18, 1.05, 0.85,
    ])
    return weights / weights.sum()


def target_spend_fraction(elapsed_day_fraction: float) -> float:
    """Target cumulative spend share at a point in the day, in [0, 1].

    ``elapsed_day_fraction`` is clock time through the day (0 at 00:00, 1 at
    24:00). The target is the traffic-weighted share of requests expected by
    then, interpolating linearly inside the current hour.
    """
    if elapsed_day_fraction <= 0:
        return 0.0
    if elapsed_day_fraction >= 1:
        return 1.0
    weights = traffic_weights()
    hour_float = elapsed_day_fraction * 24
    hour = int(hour_float)
    within = hour_float - hour
    return float(weights[:hour].sum() + within * weights[hour])


@dataclass
class BudgetPacer:
    """Per-advertiser budget state and multiplicative pacing controller.

    ``gain`` is the controller responsiveness: on each ``update`` the
    multiplier is scaled by ``exp(gain * (target_fraction - spent_fraction))``
    per advertiser, then clipped to [MIN_MULTIPLIER, MAX_MULTIPLIER]. A gain
    of 0 disables pacing (multiplier stays 1.0) while keeping the hard budget
    stop, which is the unpaced baseline.
    """

    budgets: np.ndarray                 # (n_advertisers,) daily budget in dollars
    gain: float = 4.0
    spent: np.ndarray = field(init=False)
    multiplier: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.budgets = np.asarray(self.budgets, dtype=float)
        if np.any(self.budgets < 0):
            raise ValueError("budgets must be non-negative")
        self.spent = np.zeros_like(self.budgets)
        self.multiplier = np.ones_like(self.budgets)

    @property
    def remaining(self) -> np.ndarray:
        return np.maximum(self.budgets - self.spent, 0.0)

    def exhausted(self, advertiser_ids: np.ndarray) -> np.ndarray:
        return self.remaining[advertiser_ids] <= 0

    def effective_bids(self, bids: np.ndarray, advertiser_ids: np.ndarray) -> np.ndarray:
        """Shaded bids for candidate ads; 0 for exhausted advertisers."""
        shaded = np.asarray(bids, dtype=float) * self.multiplier[advertiser_ids]
        return np.where(self.exhausted(advertiser_ids), 0.0, shaded)

    def update(self, elapsed_day_fraction: float) -> None:
        """Move multipliers toward the target spend curve.

        Ahead of target (spent fraction above target) the multiplier falls;
        behind target it rises, capped at 1.0 so bids are only ever shaded
        down from the advertiser's stated max CPC.
        """
        if self.gain == 0:
            return
        target = target_spend_fraction(elapsed_day_fraction)
        spent_fraction = np.divide(
            self.spent, self.budgets, out=np.zeros_like(self.spent), where=self.budgets > 0
        )
        error = target - spent_fraction
        self.multiplier = np.clip(
            self.multiplier * np.exp(self.gain * error), MIN_MULTIPLIER, MAX_MULTIPLIER
        )

    def charge(self, advertiser_id: int, amount: float) -> float:
        """Record spend, capped at the remaining budget. Returns amount charged."""
        charged = float(min(max(amount, 0.0), self.remaining[advertiser_id]))
        self.spent[advertiser_id] += charged
        return charged


def run_paced_auction(
    pctr: np.ndarray,
    bid: np.ndarray,
    advertiser_ids: np.ndarray,
    pacer: BudgetPacer,
    n_slots: int = N_SLOTS,
) -> tuple[np.ndarray, np.ndarray]:
    """Auction with pacing: shaded bids in, GSP prices out.

    Exhausted advertisers are excluded before ranking, so they win nothing.
    Prices come from ``run_auction`` on the shaded bids, so a winner pays at
    most its shaded bid and therefore at most its unshaded bid. With gain 0
    and no exhausted advertiser this returns exactly ``run_auction``'s result.
    Returns (winner indices into the candidate arrays, price per click).
    """
    shaded = pacer.effective_bids(bid, advertiser_ids)
    eligible = np.flatnonzero(shaded > 0)
    if len(eligible) == 0:
        return np.empty(0, dtype=int), np.empty(0)
    winners, prices = run_auction(pctr[eligible], shaded[eligible], min(n_slots, len(eligible)))
    return eligible[winners], prices


@dataclass
class DayResult:
    spent_by_hour: np.ndarray           # (24,) total charged spend per hour
    clicks_by_hour: np.ndarray          # (24,)
    impressions_by_hour: np.ndarray     # (24,)
    spent_by_advertiser: np.ndarray     # (n_advertisers,)
    exhaustion_hour: np.ndarray         # (n_advertisers,) fractional hour budget hit, nan if never
    final_multiplier: np.ndarray

    @property
    def total_spend(self) -> float:
        return float(self.spent_by_hour.sum())

    @property
    def total_clicks(self) -> int:
        return int(self.clicks_by_hour.sum())


def simulate_day(
    world: World,
    budgets: np.ndarray,
    gain: float = 4.0,
    total_requests: int = 24_000,
    candidates_per_request: int = 20,
    seed: int = 29,
    update_every: int = 100,
) -> DayResult:
    """Replay one simulated day of auctions under a pacing controller.

    Requests arrive hour by hour in proportion to ``traffic_weights``.
    Candidates are random ads, ranked by true CTR times shaded bid (the
    simulation grades pacing mechanics, not pCTR model quality, so it uses
    the ground-truth click model the way the A/B harness grades policies).
    A winner is charged its GSP price only when clicked, capped at its
    advertiser's remaining budget.

    The request stream (users, candidates, click uniforms) is drawn up front
    from ``seed``, so arms with different gains replay the same day: common
    random numbers, not independent days.
    """
    rng = np.random.default_rng(seed)
    weights = traffic_weights()
    requests_by_hour = np.maximum(np.round(weights * total_requests).astype(int), 1)
    n_requests = int(requests_by_hour.sum())
    hours = np.repeat(np.arange(24), requests_by_hour)
    users = rng.integers(0, world.n_users, size=n_requests)
    cand = rng.integers(0, world.n_ads, size=(n_requests, candidates_per_request))
    click_uniform = rng.random((n_requests, N_SLOTS))

    # True CTR for every candidate in every slot, vectorized up front.
    pctr_by_slot = np.empty((n_requests, candidates_per_request, N_SLOTS))
    for slot in range(N_SLOTS):
        pctr_by_slot[:, :, slot] = true_ctr(
            world,
            np.repeat(users, candidates_per_request),
            cand.reshape(-1),
            np.repeat(hours, candidates_per_request),
            np.full(n_requests * candidates_per_request, slot),
        ).reshape(n_requests, candidates_per_request)

    pacer = BudgetPacer(budgets=budgets, gain=gain)
    spent_by_hour = np.zeros(24)
    clicks_by_hour = np.zeros(24, dtype=int)
    impressions_by_hour = np.zeros(24, dtype=int)
    exhaustion_hour = np.full(len(budgets), np.nan)

    for i in range(n_requests):
        hour = int(hours[i])
        if i % update_every == 0:
            pacer.update((hour + (i - np.searchsorted(hours, hour)) / requests_by_hour[hour]) / 24)
        ads = cand[i]
        advertisers = world.ad_advertiser[ads]
        winners, prices = run_paced_auction(
            pctr_by_slot[i, :, 0], world.ad_bid[ads], advertisers, pacer
        )
        impressions_by_hour[hour] += len(winners)
        for slot, (winner, price) in enumerate(zip(winners, prices, strict=True)):
            if click_uniform[i, slot] < pctr_by_slot[i, winner, slot]:
                clicks_by_hour[hour] += 1
                advertiser = int(advertisers[winner])
                charged = pacer.charge(advertiser, float(price))
                spent_by_hour[hour] += charged
                if pacer.remaining[advertiser] <= 0 and np.isnan(exhaustion_hour[advertiser]):
                    exhaustion_hour[advertiser] = hour + (i - np.searchsorted(hours, hour)) / requests_by_hour[hour]

    return DayResult(
        spent_by_hour=spent_by_hour,
        clicks_by_hour=clicks_by_hour,
        impressions_by_hour=impressions_by_hour,
        spent_by_advertiser=pacer.spent.copy(),
        exhaustion_hour=exhaustion_hour,
        final_multiplier=pacer.multiplier.copy(),
    )
