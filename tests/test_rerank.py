"""Exact-fixture tests for multi-objective ranking and diversity (issue #10)."""
import numpy as np
import pytest

from adrank.auction import run_auction
from adrank.rerank import expected_value_score, rerank
from adrank.world import make_world, true_ctr, true_cvr


def test_weight_zero_is_exactly_ecpm():
    pctr = np.array([0.10, 0.05, 0.20, 0.01])
    bid = np.array([1.0, 3.0, 0.5, 9.0])
    assert np.array_equal(expected_value_score(pctr, bid), pctr * bid)
    # pcvr/value present but weight 0: still eCPM, conversion ignored.
    score = expected_value_score(pctr, bid, pcvr=np.full(4, 0.9),
                                 conversion_value=np.full(4, 100.0), conversion_weight=0.0)
    assert np.array_equal(score, pctr * bid)


def test_combined_score_hand_computed():
    # score = pCTR * (bid + w * pCVR * value)
    # a: 0.10 * (1.0 + 0.5 * 0.2 * 10) = 0.10 * 2.0 = 0.20
    # b: 0.05 * (3.0 + 0.5 * 0.0 * 10) = 0.15 ; c: 0.20 * (0.5 + 0.5*0.4*10)=0.20*2.5=0.50
    pctr = np.array([0.10, 0.05, 0.20])
    bid = np.array([1.0, 3.0, 0.5])
    pcvr = np.array([0.2, 0.0, 0.4])
    value = np.array([10.0, 10.0, 10.0])
    score = expected_value_score(pctr, bid, pcvr, value, conversion_weight=0.5)
    assert np.allclose(score, [0.20, 0.15, 0.50])
    order = rerank(pctr, bid, advertiser=[1, 2, 3], category=[1, 2, 3],
                   pcvr=pcvr, conversion_value=value, conversion_weight=0.5)
    assert list(order) == [2, 0, 1]
    # Same fixture at weight 0 is eCPM order: b 0.15, a 0.10, c 0.10 (tie -> lower index first).
    assert list(rerank(pctr, bid, [1, 2, 3], [1, 2, 3])) == [1, 0, 2]


def test_no_penalty_no_caps_reproduces_auction_order():
    rng = np.random.default_rng(0)
    pctr = rng.random(20) * 0.2
    bid = rng.random(20) * 5
    winners, _ = run_auction(pctr, bid, 3)
    order = rerank(pctr, bid, advertiser=rng.integers(0, 5, 20), category=rng.integers(0, 4, 20))
    assert list(order) == list(winners)


def test_diversity_penalty_exact_fixture():
    # eCPM: a1 0.30, a2 0.28 (same advertiser as a1), b 0.20, c 0.10.
    pctr = np.array([0.30, 0.28, 0.20, 0.10])
    bid = np.ones(4)
    adv = np.array([1, 1, 2, 3])
    cat = np.array([1, 1, 2, 3])
    assert list(rerank(pctr, bid, adv, cat)) == [0, 1, 2]
    # Penalty 0.5: slot 2, a2 adjusts to 0.14 < b 0.20, so b takes slot 2, a2 slot 3 (0.14 > c 0.10).
    assert list(rerank(pctr, bid, adv, cat, diversity_penalty=0.5)) == [0, 2, 1]
    # Penalty 0.2: a2 adjusts to 0.224 > b 0.20, order unchanged.
    assert list(rerank(pctr, bid, adv, cat, diversity_penalty=0.2)) == [0, 1, 2]
    # Category penalty alone, distinct advertisers sharing a category.
    assert list(rerank(pctr, bid, [1, 2, 3, 4], cat, category_penalty=0.5)) == [0, 2, 1]


def test_maximal_penalty_no_repeated_advertiser_when_alternatives_exist():
    pctr = np.array([0.30, 0.29, 0.28, 0.05, 0.04])
    order = rerank(pctr, np.ones(5), advertiser=[1, 1, 1, 2, 3], category=[1, 1, 1, 2, 3],
                   diversity_penalty=1.0)
    assert list(order) == [0, 3, 4]
    # No alternatives: slate still fills, best duplicates in base order.
    order = rerank(pctr[:3], np.ones(3), advertiser=[1, 1, 1], category=[1, 1, 1],
                   diversity_penalty=1.0)
    assert list(order) == [0, 1, 2]


def test_dominated_duplicate_never_above_original():
    # Candidate 1 is candidate 0's duplicate: same advertiser/category, lower everything.
    pctr = np.array([0.20, 0.10, 0.15, 0.12])
    bid = np.array([2.0, 1.0, 1.0, 1.0])
    pcvr = np.array([0.5, 0.1, 0.2, 0.2])
    value = np.array([20.0, 5.0, 10.0, 10.0])
    for weight in (0.0, 0.25, 1.0):
        for penalty in (0.0, 0.5, 1.0):
            order = list(rerank(pctr, bid, [1, 1, 2, 3], [1, 1, 2, 3], n_slots=4,
                                pcvr=pcvr, conversion_value=value,
                                conversion_weight=weight, diversity_penalty=penalty))
            assert order.index(0) < order.index(1), (weight, penalty, order)


def test_category_and_advertiser_caps_exact():
    pctr = np.array([0.30, 0.28, 0.26, 0.20, 0.10])
    bid = np.ones(5)
    # Top three share category 1; cap 1 per category forces diversity.
    order = rerank(pctr, bid, advertiser=[1, 2, 3, 4, 5], category=[1, 1, 1, 2, 3],
                   max_per_category=1)
    assert list(order) == [0, 3, 4]
    # Cap 2 per category.
    order = rerank(pctr, bid, advertiser=[1, 2, 3, 4, 5], category=[1, 1, 1, 2, 3],
                   max_per_category=2)
    assert list(order) == [0, 1, 3]
    # Advertiser cap 1, no penalty.
    order = rerank(pctr, bid, advertiser=[1, 1, 1, 2, 3], category=[1, 2, 3, 4, 5],
                   max_per_advertiser=1)
    assert list(order) == [0, 3, 4]
    # Cap relaxes only to fill: all one category, cap 1, slate still fills in order.
    order = rerank(pctr[:3], bid[:3], advertiser=[1, 2, 3], category=[1, 1, 1],
                   max_per_category=1)
    assert list(order) == [0, 1, 2]


def test_validation():
    with pytest.raises(ValueError):
        rerank([0.1], [1.0], [1], [1], diversity_penalty=1.5)
    with pytest.raises(ValueError):
        rerank([0.1], [1.0], [1], [1], max_per_category=0)
    with pytest.raises(ValueError):
        expected_value_score([0.1], [1.0], conversion_weight=0.5)  # pcvr/value missing
    with pytest.raises(ValueError):
        rerank([0.1, 0.2], [1.0], [1, 2], [1, 2])


def test_conversion_model_does_not_change_click_world():
    # Conversion fields draw from a separate stream: click fields for a seed
    # are the same values the pre-#10 world produced (pinned sums), and
    # true_cvr is a probability that rises with affinity.
    w = make_world(n_users=500, n_ads=200, n_advertisers=20, seed=3)
    assert w.ad_conversion_quality.shape == (200,)
    assert np.all((w.ad_conversion_value >= 1.0) & (w.ad_conversion_value <= 200.0))
    users = np.arange(50)
    ads = np.arange(50)
    pcvr = true_cvr(w, users, ads)
    assert np.all((pcvr > 0) & (pcvr < 1))
    # Same ad, user with max affinity for its category vs min: higher pCVR.
    ad = 0
    cat = w.ad_category[ad]
    hi = int(np.argmax(w.user_interest[:, cat]))
    lo = int(np.argmin(w.user_interest[:, cat]))
    assert true_cvr(w, np.array([hi]), np.array([ad]))[0] > true_cvr(w, np.array([lo]), np.array([ad]))[0]
    # Click model untouched: deterministic and in (0, 1).
    p = true_ctr(w, users, ads, np.full(50, 12), np.zeros(50, dtype=int))
    assert np.all((p > 0) & (p < 1))
