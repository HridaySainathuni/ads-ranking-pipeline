import numpy as np

from adrank.auction import RESERVE_CPC, rank_batch, run_auction


def test_ranks_by_expected_value_not_bid():
    pctr = np.array([0.01, 0.10, 0.05])
    bid = np.array([5.0, 1.0, 1.0])   # eCPM: 0.05, 0.10, 0.05
    winners, _ = run_auction(pctr, bid, n_slots=2)
    assert winners[0] == 1


def test_second_price_is_between_reserve_and_bid():
    rng = np.random.default_rng(0)
    pctr, bid = rng.uniform(0.01, 0.2, 20), rng.uniform(0.1, 5, 20)
    winners, prices = run_auction(pctr, bid, n_slots=3)
    assert np.all(prices >= RESERVE_CPC)
    assert np.all(prices <= bid[winners] + 1e-12)


def test_batch_matches_single_auction():
    rng = np.random.default_rng(1)
    pctr, bid = rng.uniform(0.01, 0.2, (5, 20)), rng.uniform(0.1, 5, (5, 20))
    winners, prices = rank_batch(pctr, bid, n_slots=3)
    for i in range(5):
        w, p = run_auction(pctr[i], bid[i], n_slots=3)
        assert np.array_equal(w, winners[i])
        assert np.allclose(p, prices[i])
