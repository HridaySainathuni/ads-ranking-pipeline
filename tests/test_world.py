import numpy as np

from adrank import world


def test_world_is_deterministic():
    a = world.make_world(n_users=100, n_ads=50, seed=1)
    b = world.make_world(n_users=100, n_ads=50, seed=1)
    assert np.array_equal(a.ad_bid, b.ad_bid)
    assert np.array_equal(a.user_interest, b.user_interest)


def test_logs_have_expected_shape_and_ctr(small_world):
    logs = world.log_impressions(small_world, n_days=3, requests_per_day=500)
    assert len(logs["click"]) == 3 * 500 * world.N_SLOTS
    assert 0.005 < logs["click"].mean() < 0.15


def test_lower_slots_click_less(small_world):
    users = np.zeros(3, dtype=int)
    ads = np.zeros(3, dtype=int)
    hours = np.full(3, 12)
    p = world.true_ctr(small_world, users, ads, hours, np.arange(3))
    assert p[0] > p[1] > p[2]


def test_content_views_follow_interests(small_world):
    views = world.log_content_views(small_world, n_days=7)
    user = int(np.bincount(views["user_id"]).argmax())
    mine = views["category"][views["user_id"] == user]
    top = int(np.argmax(small_world.user_interest[user]))
    assert np.bincount(mine, minlength=world.N_CATEGORIES).argmax() == top
