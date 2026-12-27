"""A synthetic ad marketplace with a known ground-truth click model.

Real ad logs are private, so this module builds a world where we know the true
click probability of every (user, ad, context). That lets the pipeline train on
logged impressions and then measure online effects (an A/B test) against the
truth, which you can't do with a public offline dataset.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_CATEGORIES = 16
DEVICES = np.array(["ios", "android"])
N_SLOTS = 3


@dataclass
class World:
    seed: int
    user_interest: np.ndarray      # (n_users, n_categories) affinity weights
    user_activity: np.ndarray      # (n_users,) baseline propensity to click
    user_device: np.ndarray        # (n_users,) 0 = ios, 1 = android
    ad_category: np.ndarray        # (n_ads,)
    ad_quality: np.ndarray         # (n_ads,) creative quality, unknown to the platform
    ad_advertiser: np.ndarray      # (n_ads,)
    ad_bid: np.ndarray             # (n_ads,) max cost per click, in dollars
    # Post-click conversion model (issue #10). Optional so hand-built worlds
    # in older tests keep working; make_world always fills both.
    ad_conversion_quality: np.ndarray | None = None   # (n_ads,) landing-page quality, unknown to the platform
    ad_conversion_value: np.ndarray | None = None     # (n_ads,) dollars of value per conversion

    @property
    def n_users(self) -> int:
        return len(self.user_activity)

    @property
    def n_ads(self) -> int:
        return len(self.ad_quality)


def make_world(n_users: int = 20_000, n_ads: int = 2_000, n_advertisers: int = 200, seed: int = 7) -> World:
    rng = np.random.default_rng(seed)
    interest = rng.dirichlet(np.full(N_CATEGORIES, 0.3), size=n_users)
    activity = rng.normal(0.0, 0.5, size=n_users)
    device = rng.integers(0, 2, size=n_users)
    advertiser = rng.integers(0, n_advertisers, size=n_ads)
    # Advertisers specialize, so an ad's category mostly follows its advertiser.
    adv_cat = rng.integers(0, N_CATEGORIES, size=n_advertisers)
    category = np.where(rng.random(n_ads) < 0.8, adv_cat[advertiser], rng.integers(0, N_CATEGORIES, size=n_ads))
    quality = rng.normal(0.0, 0.6, size=n_ads)
    bid = np.round(rng.lognormal(mean=-0.2, sigma=0.6, size=n_ads), 2).clip(0.05, 10.0)
    # Conversion fields draw from a separate stream, after every click-model
    # draw above, so adding them leaves every existing field bit-identical
    # for a given seed. Click results measured before issue #10 stand.
    conv_rng = np.random.default_rng(seed + 7919)
    conversion_quality = conv_rng.normal(0.0, 0.7, size=n_ads)
    conversion_value = np.round(conv_rng.lognormal(mean=np.log(20.0), sigma=0.8, size=n_ads), 2).clip(1.0, 200.0)
    return World(seed, interest, activity, device, category, quality, advertiser, bid,
                 conversion_quality, conversion_value)


POSITION_BIAS = np.array([0.0, -0.45, -0.8])   # log-odds penalty for slots 2 and 3
ANDROID_EXTRA_BIAS = 1.6                        # smaller median screen: lower slots fall off faster
BASE_LOGIT = -4.1


def hour_effect(hour: np.ndarray) -> np.ndarray:
    # Evenings click more than early mornings.
    return 0.25 * np.sin((hour - 14) / 24 * 2 * np.pi)


def true_ctr(w: World, users: np.ndarray, ads: np.ndarray, hour: np.ndarray, slot: np.ndarray) -> np.ndarray:
    """Ground-truth click probability. The models never see this function."""
    affinity = w.user_interest[users, w.ad_category[ads]]          # 0..1
    android = w.user_device[users]
    logit = (
        BASE_LOGIT
        + 2.6 * np.tanh(5.0 * affinity)                             # interest saturates quickly
        + 0.6 * (affinity > 0.3) * (hour >= 18)                     # evening browsing in core interests
        + w.ad_quality[ads]
        + w.user_activity[users]
        + 0.15 * android
        + hour_effect(hour)
        + POSITION_BIAS[slot] * (1 + ANDROID_EXTRA_BIAS * android)
    )
    return 1.0 / (1.0 + np.exp(-logit))


CONVERSION_BASE_LOGIT = -2.2


def true_cvr(w: World, users: np.ndarray, ads: np.ndarray) -> np.ndarray:
    """Ground-truth conversion probability given a click. Simulated assumption.

    Depends on the same user-category affinity as clicks (a user who cares
    about the category converts more), the ad's conversion quality (landing
    page, independent of creative quality), and weakly on creative quality.
    No position or hour effect: conversion happens after the click, off the
    slate. The ranking code never sees this function; the bench grades
    policies against it the way the A/B harness grades against true_ctr.
    """
    if w.ad_conversion_quality is None:
        raise ValueError("world has no conversion model; build it with make_world")
    affinity = w.user_interest[users, w.ad_category[ads]]
    logit = (
        CONVERSION_BASE_LOGIT
        + 1.8 * np.tanh(5.0 * affinity)
        + w.ad_conversion_quality[ads]
        + 0.3 * w.ad_quality[ads]
    )
    return 1.0 / (1.0 + np.exp(-logit))


def log_impressions(
    w: World, n_days: int = 14, requests_per_day: int = 14_000, seed: int = 11, *, epsilon: float | None = None
):
    """Impression logs from a simple production policy: rank candidates by bid with noise.

    Each request draws 20 candidate ads and fills N_SLOTS slots. Returns a dict of numpy
    columns, one row per impression. With epsilon set, use exact-propensity
    exploration instead, leaving the legacy policy unchanged by default.
    """
    if epsilon is not None:
        return log_exploration(w, n_days, requests_per_day, seed, epsilon=epsilon).impressions
    rng = np.random.default_rng(seed)
    n = n_days * requests_per_day
    day = np.repeat(np.arange(n_days), requests_per_day)
    user = rng.integers(0, w.n_users, size=n)
    hour = rng.integers(0, 24, size=n)
    cand = rng.integers(0, w.n_ads, size=(n, 20))
    # Logging policy: bid times a noisy multiplier. The noise gives every ad some exposure.
    score = w.ad_bid[cand] * rng.lognormal(0.0, 0.8, size=cand.shape)
    top = np.argsort(-score, axis=1)[:, :N_SLOTS]
    ads = np.take_along_axis(cand, top, axis=1)                     # (n, N_SLOTS)

    rows_user = np.repeat(user, N_SLOTS)
    rows_ad = ads.reshape(-1)
    rows_slot = np.tile(np.arange(N_SLOTS), n)
    rows_hour = np.repeat(hour, N_SLOTS)
    p = true_ctr(w, rows_user, rows_ad, rows_hour, rows_slot)
    click = (rng.random(len(p)) < p).astype(np.int8)
    return {
        "request_id": np.repeat(np.arange(n), N_SLOTS),
        "day": np.repeat(day, N_SLOTS).astype(np.int32),
        "hour": rows_hour.astype(np.int32),
        "user_id": rows_user.astype(np.int32),
        "ad_id": rows_ad.astype(np.int32),
        "advertiser_id": w.ad_advertiser[rows_ad].astype(np.int32),
        "category": w.ad_category[rows_ad].astype(np.int32),
        "device": DEVICES[w.user_device[rows_user]],
        "slot": rows_slot.astype(np.int32),
        "bid": w.ad_bid[rows_ad],
        "click": click,
    }


def log_content_views(w: World, n_days: int = 14, seed: int = 13):
    """Organic engagement logs: which content categories each user viewed each day.

    Ads ranking leans on organic engagement because most users click ads rarely but
    view content constantly. Views are drawn from each user's true interests.
    """
    rng = np.random.default_rng(seed)
    rate = 4.0 * np.exp(0.5 * w.user_activity)                       # active users view more
    counts = rng.poisson(np.tile(rate, n_days))                       # (n_days * n_users,)
    day = np.repeat(np.repeat(np.arange(n_days), w.n_users), counts)
    user = np.repeat(np.tile(np.arange(w.n_users), n_days), counts)
    cum = np.cumsum(w.user_interest, axis=1)
    u = rng.random(len(user))
    category = np.minimum((u[:, None] > cum[user]).sum(axis=1), N_CATEGORIES - 1)
    return {"day": day.astype(np.int32), "user_id": user.astype(np.int32), "category": category.astype(np.int32)}


@dataclass
class ExplorationLog:
    """Logged impressions plus candidate context for counterfactual evaluation."""

    impressions: dict[str, np.ndarray]
    candidates: np.ndarray
    selected: np.ndarray
    propensities: np.ndarray  # request x slot x candidate


def slate_propensities(scores: np.ndarray, epsilon: float, n_slots: int = N_SLOTS) -> np.ndarray:
    """Marginal P(candidate at slot | context) for a mixture of whole slates.

    With probability 1-epsilon use the stable descending score order; otherwise
    take the first n_slots of a uniform random permutation. These are marginal,
    not conditional-on-previous-slot probabilities or joint slate likelihoods.
    """
    scores = np.asarray(scores)
    if scores.ndim != 2 or not 1 <= n_slots <= scores.shape[1]:
        raise ValueError("scores must be request x candidate with enough candidates")
    if not 0 <= epsilon <= 1 or not np.isfinite(scores).all():
        raise ValueError("epsilon must be in [0, 1] and scores finite")
    n, k = scores.shape
    probs = np.full((n, n_slots, k), epsilon / k, dtype=float)
    greedy = np.argsort(-scores, axis=1, kind="stable")[:, :n_slots]
    probs[np.arange(n)[:, None], np.arange(n_slots), greedy] += 1 - epsilon
    return probs


def log_exploration(
    w: World, n_days: int = 14, requests_per_day: int = 14_000, seed: int = 11, *, epsilon: float = 0.2
) -> ExplorationLog:
    """Epsilon-greedy bid ordering with exact marginal ad/slot propensities.

    Sample unique candidates so each action is an ad, not a duplicate draw.
    Candidate context is retained separately; the impression table contains
    the selected action's marginal probability and the original slot.
    """
    if w.n_ads < N_SLOTS or n_days < 1 or requests_per_day < 1:
        raise ValueError("need at least one request and enough distinct ads")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be in [0, 1]")
    rng = np.random.default_rng(seed)
    n = n_days * requests_per_day
    k = min(20, w.n_ads)
    user = rng.integers(0, w.n_users, size=n)
    hour = rng.integers(0, 24, size=n)
    candidates = np.stack([rng.choice(w.n_ads, k, replace=False) for _ in range(n)])
    score = w.ad_bid[candidates]
    probs = slate_propensities(score, epsilon)
    greedy = np.argsort(-score, axis=1, kind="stable")[:, :N_SLOTS]
    random_order = rng.permuted(np.broadcast_to(np.arange(k), score.shape), axis=1)[:, :N_SLOTS]
    selected = np.where((rng.random(n) < epsilon)[:, None], random_order, greedy)
    ads = np.take_along_axis(candidates, selected, axis=1).reshape(-1)
    rows_user = np.repeat(user, N_SLOTS)
    rows_slot = np.tile(np.arange(N_SLOTS), n)
    rows_hour = np.repeat(hour, N_SLOTS)
    p = true_ctr(w, rows_user, ads, rows_hour, rows_slot)
    impressions = {
        "request_id": np.repeat(np.arange(n), N_SLOTS),
        "day": np.repeat(np.arange(n_days), requests_per_day * N_SLOTS).astype(np.int32),
        "hour": rows_hour.astype(np.int32),
        "user_id": rows_user.astype(np.int32),
        "ad_id": ads.astype(np.int32),
        "advertiser_id": w.ad_advertiser[ads].astype(np.int32),
        "category": w.ad_category[ads].astype(np.int32),
        "device": DEVICES[w.user_device[rows_user]],
        "slot": rows_slot.astype(np.int32),
        "bid": w.ad_bid[ads],
        "click": (rng.random(p.size) < p).astype(np.int8),
        "propensity": probs[np.arange(n)[:, None], np.arange(N_SLOTS), selected].reshape(-1),
    }
    return ExplorationLog(impressions, candidates, selected, probs)
