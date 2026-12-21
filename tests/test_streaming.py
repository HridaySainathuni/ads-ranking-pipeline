"""Exact update math and batch parity for streaming decayed features."""
from __future__ import annotations

import math

import pytest

from adrank.streaming import (
    PRIOR_IMPS,
    ImpressionEvent,
    StreamingFeatures,
    batch_point_in_time,
    consistency,
    decay_factor,
    simulate_stream,
    smoothed_ctr,
    staleness_summary,
)

HL = 3600.0  # 1 hour half-life keeps the hand math readable
GLOBAL = 0.05


def ev(ts, user=1, ad=10, adv=100, cat=3, click=0):
    return ImpressionEvent(ts, user, ad, adv, cat, click)


def test_prior_matches_batch_pipeline():
    # adrank/features.py PRIOR_IMPS; duplicated in streaming to avoid PySpark.
    assert PRIOR_IMPS == 50.0


def test_decay_factor_exact():
    assert decay_factor(0.0, HL) == 1.0
    assert decay_factor(HL, HL) == 0.5
    assert decay_factor(2 * HL, HL) == 0.25
    assert decay_factor(HL / 2, HL) == pytest.approx(math.sqrt(0.5), rel=1e-15)


def test_smoothed_ctr_exact():
    # No history falls back to the prior, matching the batch pipeline.
    assert smoothed_ctr(0.0, 0.0, GLOBAL) == GLOBAL
    assert smoothed_ctr(5.0, 50.0, GLOBAL) == pytest.approx((5.0 + 50 * GLOBAL) / 100.0, rel=1e-15)


def test_single_event_then_one_half_life():
    stream = StreamingFeatures(GLOBAL, half_life_seconds=HL)
    stream.update(ev(0.0, click=1))
    at_zero = stream.features(1, 10, 100, 3, at_ts=0.0)
    assert at_zero["ad_ctr_decay"] == pytest.approx((1 + 50 * GLOBAL) / 51, rel=1e-15)
    assert at_zero["ad_log_imps_decay"] == pytest.approx(math.log1p(1.0), rel=1e-15)
    # One half-life later the event counts half: imps 0.5, clicks 0.5.
    later = stream.features(1, 10, 100, 3, at_ts=HL)
    assert later["ad_ctr_decay"] == pytest.approx((0.5 + 50 * GLOBAL) / 50.5, rel=1e-15)
    assert later["ad_log_imps_decay"] == pytest.approx(math.log1p(0.5), rel=1e-15)
    # All four aggregates saw the same single event.
    for prefix in ("user", "ad", "advertiser", "user_cat"):
        assert later[f"{prefix}_ctr_decay"] == later["ad_ctr_decay"]


def test_two_events_exact_update_math():
    stream = StreamingFeatures(GLOBAL, half_life_seconds=HL)
    stream.update(ev(0.0, click=1))
    stream.update(ev(HL, click=0))
    # At t=HL: first event decayed to 0.5 imps / 0.5 clicks, plus 1 / 0.
    feats = stream.features(1, 10, 100, 3, at_ts=HL)
    assert feats["user_ctr_decay"] == pytest.approx((0.5 + 50 * GLOBAL) / 51.5, rel=1e-15)
    assert feats["user_log_imps_decay"] == pytest.approx(math.log1p(1.5), rel=1e-15)


def test_unseen_entity_gets_prior():
    stream = StreamingFeatures(GLOBAL, half_life_seconds=HL)
    stream.update(ev(0.0, click=1))
    feats = stream.features(999, 888, 777, 3, at_ts=HL)
    for prefix in ("user", "ad", "advertiser", "user_cat"):
        assert feats[f"{prefix}_ctr_decay"] == GLOBAL
        assert feats[f"{prefix}_log_imps_decay"] == 0.0


def test_aggregates_are_keyed_separately():
    stream = StreamingFeatures(GLOBAL, half_life_seconds=HL)
    stream.update(ev(0.0, user=1, ad=10, cat=3, click=1))
    stream.update(ev(0.0, user=2, ad=10, cat=3, click=0))
    feats = stream.features(1, 10, 100, 3, at_ts=0.0)
    # Ad saw both events, user 1 and user_cat (1, 3) saw only the click.
    assert feats["ad_log_imps_decay"] == pytest.approx(math.log1p(2.0), rel=1e-15)
    assert feats["user_log_imps_decay"] == pytest.approx(math.log1p(1.0), rel=1e-15)
    assert feats["user_cat_ctr_decay"] > feats["ad_ctr_decay"]


# Hand-computed fixture: events at t = 0, HL, 2HL; query at 3HL.
# Weights at query: 1/8, 1/4, 1/2. Clicks on the first and third events.
FIXTURE = [ev(0.0, click=1), ev(HL, click=0), ev(2 * HL, click=1)]
FIXTURE_IMPS = 0.125 + 0.25 + 0.5
FIXTURE_CLICKS = 0.125 + 0.5


def test_batch_parity_fixture_exact():
    batch = batch_point_in_time(FIXTURE, at_ts=3 * HL, global_ctr=GLOBAL, half_life_seconds=HL)
    ctr, log_imps, age = batch[("ad", 10)]
    assert ctr == pytest.approx((FIXTURE_CLICKS + 50 * GLOBAL) / (FIXTURE_IMPS + 50), rel=1e-15)
    assert log_imps == pytest.approx(math.log1p(FIXTURE_IMPS), rel=1e-15)
    assert age == HL  # newest event at 2HL, queried at 3HL

    stream = StreamingFeatures(GLOBAL, half_life_seconds=HL)
    for event in FIXTURE:
        stream.update(event)
    report = consistency(stream.snapshot(3 * HL), batch)
    assert report["entities_compared"] == 4
    assert report["only_in_streaming"] == 0
    assert report["only_in_batch"] == 0
    assert report["ctr_abs_err_max"] < 1e-15
    assert report["log_imps_abs_err_max"] < 1e-15


def test_batch_point_in_time_excludes_future_and_same_ts():
    events = [ev(0.0, click=1), ev(HL, click=1), ev(2 * HL, click=1)]
    batch = batch_point_in_time(events, at_ts=HL, global_ctr=GLOBAL, half_life_seconds=HL)
    # Only the t=0 event counts; the event at exactly the query time is out,
    # so a feature never includes the impression it is scoring.
    ctr, log_imps, age = batch[("user", 1)]
    assert log_imps == pytest.approx(math.log1p(0.5), rel=1e-15)
    assert ctr == pytest.approx((0.5 + 50 * GLOBAL) / 50.5, rel=1e-15)
    assert age == HL


def test_late_event_arrival_order_does_not_change_state():
    in_order = StreamingFeatures(GLOBAL, half_life_seconds=HL)
    shuffled = StreamingFeatures(GLOBAL, half_life_seconds=HL)
    for event in FIXTURE:
        in_order.update(event)
    for event in reversed(FIXTURE):  # every event after the first is late
        shuffled.update(event)
    batch = batch_point_in_time(FIXTURE, at_ts=3 * HL, global_ctr=GLOBAL, half_life_seconds=HL)
    assert consistency(shuffled.snapshot(3 * HL), batch)["ctr_abs_err_max"] < 1e-15
    for entity, values in in_order.snapshot(3 * HL).items():
        assert shuffled.snapshot(3 * HL)[entity] == pytest.approx(values)


def test_staleness_summary_exact():
    summary = staleness_summary([3600.0, 2 * 3600.0, 3 * 3600.0, 100 * 3600.0], stale_after_seconds=24 * 3600.0)
    assert summary["entities"] == 4
    assert summary["age_p50_hours"] == pytest.approx(2.5)
    assert summary["age_max_hours"] == 100.0
    assert summary["stale_share"] == 0.25
    assert staleness_summary([])["entities"] == 0


def test_stream_staleness_ages():
    stream = StreamingFeatures(GLOBAL, half_life_seconds=HL)
    stream.update(ev(0.0, user=1))
    stream.update(ev(10 * HL, user=2))
    summary = stream.staleness(at_ts=10 * HL, stale_after_seconds=5 * HL)
    assert summary["user"]["entities"] == 2
    assert summary["user"]["age_max_hours"] == 10.0
    assert summary["user"]["stale_share"] == 0.5
    # The shared ad was refreshed by the second event.
    assert summary["ad"]["age_max_hours"] == 0.0


def test_simulated_stream_parity_and_shape():
    events = simulate_stream(n_events=20_000, days=3.0, seed=5)
    assert len(events) == 20_000
    assert all(a.ts <= b.ts for a, b in zip(events, events[1:]))
    global_ctr = sum(e.click for e in events) / len(events)
    stream = StreamingFeatures(global_ctr)
    for event in events:
        stream.update(event)
    at_ts = 3 * 86400.0
    batch = batch_point_in_time(events, at_ts=at_ts, global_ctr=global_ctr)
    report = consistency(stream.snapshot(at_ts), batch)
    assert report["entities_compared"] > 10_000
    assert report["only_in_streaming"] == 0
    assert report["only_in_batch"] == 0
    assert report["ctr_abs_err_max"] < 1e-12
    assert report["log_imps_abs_err_max"] < 1e-12


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        StreamingFeatures(GLOBAL, half_life_seconds=0.0)
    with pytest.raises(ValueError):
        StreamingFeatures(1.5)
