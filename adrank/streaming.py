"""Streaming (online) feature updates with exponential decay.

The batch pipeline in adrank/features.py rebuilds 7-day point-in-time
aggregates once a day, so serving features are up to a day stale and every
event in the window counts equally until it falls out. This module is the
online counterpart: each impression updates the same four aggregates
(user, ad, advertiser, user x category) incrementally, with older events
decaying exponentially instead of dropping out at a window edge.

State per entity is three numbers: decayed impressions, decayed clicks, and
the timestamp they are anchored at. An event at time t first decays the
state to t by 0.5 ** ((t - last) / half_life), then adds 1 impression and
the click. The feature read at time q decays the state to q and applies the
same prior smoothing as the batch pipeline:

    ctr = (decayed_clicks + PRIOR_IMPS * global_ctr) / (decayed_imps + PRIOR_IMPS)
    log_imps = log1p(decayed_imps)

Because decay is linear, a late event (timestamp before the entity's anchor)
can be folded in exactly: its contribution is decayed forward to the anchor
and added, without moving the anchor. Order of arrival therefore does not
change the result, which the parity check below relies on.

Consistency target: batch_point_in_time recomputes the same decayed
features from the raw event log using only events with ts < query time.
That is deliberately not the Spark 7-day uniform window. Decay changes the
feature definition, so adopting these features means retraining on decayed
point-in-time features, not swapping them under a model trained on the
windowed ones. What parity proves is narrower and still necessary: the
incremental state and a from-scratch recomputation of the same definition
agree, so online serving and offline training see the same numbers.

Staleness is reported as the age of the newest event included in an
entity's feature. For streaming that is query time minus the entity's last
event. For a daily batch snapshot it is query time minus the entity's last
event before the snapshot was taken, which is at least the snapshot lag.

All data here is simulated. Click labels arrive with the impression event;
real click labels lag and would need a delayed-label join this module does
not model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Same smoothing prior as adrank/features.py. Duplicated rather than imported
# so this module does not pull in PySpark; a test pins the value.
PRIOR_IMPS = 50.0
DEFAULT_HALF_LIFE_SECONDS = 48 * 3600.0  # 2 days
AGGREGATE_PREFIXES = ("user", "ad", "advertiser", "user_cat")


@dataclass(frozen=True)
class ImpressionEvent:
    ts: float  # seconds since stream start
    user_id: int
    ad_id: int
    advertiser_id: int
    category: int
    click: int


def _keys(event: ImpressionEvent) -> tuple[tuple[str, object], ...]:
    return (
        ("user", event.user_id),
        ("ad", event.ad_id),
        ("advertiser", event.advertiser_id),
        ("user_cat", (event.user_id, event.category)),
    )


def decay_factor(dt_seconds: float, half_life_seconds: float) -> float:
    return 0.5 ** (dt_seconds / half_life_seconds)


def smoothed_ctr(decayed_clicks: float, decayed_imps: float, global_ctr: float, prior_imps: float = PRIOR_IMPS) -> float:
    return (decayed_clicks + prior_imps * global_ctr) / (decayed_imps + prior_imps)


class StreamingFeatures:
    """Incremental decayed aggregates over an impression stream."""

    def __init__(
        self,
        global_ctr: float,
        half_life_seconds: float = DEFAULT_HALF_LIFE_SECONDS,
        prior_imps: float = PRIOR_IMPS,
    ):
        if half_life_seconds <= 0:
            raise ValueError("half_life_seconds must be positive")
        if not 0.0 < global_ctr < 1.0:
            raise ValueError("global_ctr must be in (0, 1)")
        self.global_ctr = global_ctr
        self.half_life_seconds = half_life_seconds
        self.prior_imps = prior_imps
        # prefix -> key -> [decayed_imps, decayed_clicks, anchor_ts]
        self._state: dict[str, dict[object, list[float]]] = {p: {} for p in AGGREGATE_PREFIXES}
        self.events_applied = 0

    def update(self, event: ImpressionEvent) -> None:
        for prefix, key in _keys(event):
            table = self._state[prefix]
            state = table.get(key)
            if state is None:
                table[key] = [1.0, float(event.click), event.ts]
            elif event.ts >= state[2]:
                factor = decay_factor(event.ts - state[2], self.half_life_seconds)
                state[0] = state[0] * factor + 1.0
                state[1] = state[1] * factor + event.click
                state[2] = event.ts
            else:
                # Late event: decay its contribution forward to the anchor.
                # Exact because decay is linear, so arrival order cannot
                # change the final state.
                factor = decay_factor(state[2] - event.ts, self.half_life_seconds)
                state[0] += factor
                state[1] += event.click * factor
        self.events_applied += 1

    def _read(self, prefix: str, key: object, at_ts: float) -> tuple[float, float, float | None]:
        """(ctr, log_imps, age_seconds) for one entity; age None if unseen."""
        state = self._state[prefix].get(key)
        if state is None:
            return self.global_ctr, 0.0, None
        factor = decay_factor(at_ts - state[2], self.half_life_seconds)
        imps = state[0] * factor
        clicks = state[1] * factor
        ctr = smoothed_ctr(clicks, imps, self.global_ctr, self.prior_imps)
        return ctr, math.log1p(imps), at_ts - state[2]

    def features(self, user_id: int, ad_id: int, advertiser_id: int, category: int, at_ts: float) -> dict[str, float]:
        """Decayed features for one candidate, keyed like the batch names with _decay."""
        probe = ImpressionEvent(at_ts, user_id, ad_id, advertiser_id, category, 0)
        out: dict[str, float] = {}
        for prefix, key in _keys(probe):
            ctr, log_imps, _ = self._read(prefix, key, at_ts)
            out[f"{prefix}_ctr_decay"] = ctr
            out[f"{prefix}_log_imps_decay"] = log_imps
        return out

    def snapshot(self, at_ts: float) -> dict[tuple[str, object], tuple[float, float, float | None]]:
        """Every known entity's (ctr, log_imps, age_seconds) decayed to at_ts."""
        return {
            (prefix, key): self._read(prefix, key, at_ts)
            for prefix in AGGREGATE_PREFIXES
            for key in self._state[prefix]
        }

    def staleness(self, at_ts: float, stale_after_seconds: float = 24 * 3600.0) -> dict[str, dict]:
        """Age of the newest event in each entity's feature, per aggregate."""
        return {
            prefix: staleness_summary(
                [at_ts - state[2] for state in self._state[prefix].values()], stale_after_seconds
            )
            for prefix in AGGREGATE_PREFIXES
        }


def staleness_summary(ages_seconds: list[float], stale_after_seconds: float = 24 * 3600.0) -> dict:
    if not ages_seconds:
        return {"entities": 0, "age_p50_hours": None, "age_p95_hours": None,
                "age_max_hours": None, "stale_share": None}
    ages = np.asarray(ages_seconds, dtype=np.float64)
    return {
        "entities": int(len(ages)),
        "age_p50_hours": float(np.percentile(ages, 50) / 3600.0),
        "age_p95_hours": float(np.percentile(ages, 95) / 3600.0),
        "age_max_hours": float(ages.max() / 3600.0),
        "stale_share": float((ages > stale_after_seconds).mean()),
    }


def batch_point_in_time(
    events: list[ImpressionEvent],
    at_ts: float,
    global_ctr: float,
    half_life_seconds: float = DEFAULT_HALF_LIFE_SECONDS,
    prior_imps: float = PRIOR_IMPS,
) -> dict[tuple[str, object], tuple[float, float, float | None]]:
    """Decayed features recomputed from the log, events with ts < at_ts only.

    This is the offline definition the streaming state must match. Age is
    at_ts minus the entity's newest included event.
    """
    totals: dict[tuple[str, object], list[float]] = {}
    for event in events:
        if event.ts >= at_ts:
            continue
        weight = decay_factor(at_ts - event.ts, half_life_seconds)
        for prefix, key in _keys(event):
            entry = totals.setdefault((prefix, key), [0.0, 0.0, event.ts])
            entry[0] += weight
            entry[1] += event.click * weight
            entry[2] = max(entry[2], event.ts)
    return {
        entity: (
            smoothed_ctr(clicks, imps, global_ctr, prior_imps),
            math.log1p(imps),
            at_ts - last_ts,
        )
        for entity, (imps, clicks, last_ts) in totals.items()
    }


def consistency(
    streaming: dict[tuple[str, object], tuple[float, float, float | None]],
    batch: dict[tuple[str, object], tuple[float, float, float | None]],
) -> dict:
    """Parity between a streaming snapshot and the batch recomputation."""
    shared = streaming.keys() & batch.keys()
    ctr_err = [abs(streaming[k][0] - batch[k][0]) for k in shared]
    log_imps_err = [abs(streaming[k][1] - batch[k][1]) for k in shared]
    return {
        "entities_compared": len(shared),
        "only_in_streaming": len(streaming.keys() - batch.keys()),
        "only_in_batch": len(batch.keys() - streaming.keys()),
        "ctr_abs_err_max": max(ctr_err, default=0.0),
        "ctr_abs_err_mean": float(np.mean(ctr_err)) if ctr_err else 0.0,
        "log_imps_abs_err_max": max(log_imps_err, default=0.0),
        "log_imps_abs_err_mean": float(np.mean(log_imps_err)) if log_imps_err else 0.0,
    }


def simulate_stream(
    n_events: int = 200_000,
    days: float = 7.0,
    n_users: int = 20_000,
    n_ads: int = 2_000,
    n_advertisers: int = 200,
    n_categories: int = 16,
    seed: int = 11,
) -> list[ImpressionEvent]:
    """Simulated impression stream, sorted by timestamp.

    Ad popularity is Zipf-like, each ad has a hidden quality, each user a
    hidden activity, and click probability combines both with a category
    affinity. Nothing here is real traffic.
    """
    rng = np.random.default_rng(seed)
    ad_category = rng.integers(0, n_categories, n_ads)
    ad_advertiser = rng.integers(0, n_advertisers, n_ads)
    ad_quality = rng.beta(2.0, 40.0, n_ads)  # mean CTR near 5% before affinity
    user_activity = rng.lognormal(0.0, 0.5, n_users)
    user_affinity = rng.integers(0, n_categories, n_users)

    ranks = np.arange(1, n_ads + 1)
    ad_weights = 1.0 / ranks**0.7
    ad_weights /= ad_weights.sum()
    rng.shuffle(ad_weights)

    ts = np.sort(rng.uniform(0.0, days * 86400.0, n_events))
    users = rng.integers(0, n_users, n_events)
    ads = rng.choice(n_ads, size=n_events, p=ad_weights)
    affinity = np.where(ad_category[ads] == user_affinity[users], 1.8, 0.8)
    p_click = np.clip(ad_quality[ads] * user_activity[users] * affinity, 0.0, 0.95)
    clicks = (rng.uniform(size=n_events) < p_click).astype(int)

    return [
        ImpressionEvent(float(t), int(u), int(a), int(ad_advertiser[a]), int(ad_category[a]), int(c))
        for t, u, a, c in zip(ts, users, ads, clicks)
    ]
