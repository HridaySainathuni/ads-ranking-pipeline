import numpy as np

from adrank.retrieval import (
    EMBED_DIM,
    ExactIndex,
    TwoTowerModel,
    ad_features,
    recall_at_k,
    user_features,
)


def _toy(seed=3):
    rng = np.random.default_rng(seed)
    shares = rng.dirichlet(np.full(16, 0.5), size=40)
    u_feats = user_features(shares, rng.uniform(0, 0.1, 40), rng.uniform(0, 5, 40))
    a_feats = ad_features(rng.integers(0, 16, 30), rng.normal(0, 1, 30), rng.uniform(0, 0.1, 30), rng.uniform(0, 5, 30))
    return u_feats, a_feats, rng.integers(0, 5, 30)


def test_embedding_shapes_and_normalization():
    u_feats, a_feats, adv = _toy()
    model = TwoTowerModel.init(n_advertisers=5, seed=1)
    u_emb = model.embed_users(u_feats)
    a_emb = model.embed_ads(a_feats, adv)
    assert u_emb.shape == (40, EMBED_DIM)
    assert a_emb.shape == (30, EMBED_DIM)
    assert np.allclose(np.linalg.norm(u_emb, axis=1), 1.0, atol=1e-9)
    assert np.allclose(np.linalg.norm(a_emb, axis=1), 1.0, atol=1e-9)


def test_exact_search_matches_brute_force_and_top1():
    u_feats, a_feats, adv = _toy()
    model = TwoTowerModel.init(n_advertisers=5, seed=1)
    a_emb = model.embed_ads(a_feats, adv)
    index = ExactIndex(a_emb)
    u_emb = model.embed_users(u_feats)
    ids, scores = index.search(u_emb, k=10)
    brute = np.argsort(-(u_emb @ a_emb.T), axis=1)[:, :10]
    assert (ids == brute).all()
    assert (np.diff(scores, axis=1) <= 1e-12).all()
    # Exact search never misses its own top-1.
    assert recall_at_k(ids[:, :1], brute[:, :1]) == 1.0


def test_cold_user_and_ad_fallback():
    cold_user = user_features(np.zeros((1, 16)), np.array([0.03]), np.array([0.0]))
    assert np.allclose(cold_user[0, :16], 1.0 / 16)
    model = TwoTowerModel.init(n_advertisers=5, seed=1)
    emb = model.embed_users(cold_user)
    assert np.isfinite(emb).all() and np.allclose(np.linalg.norm(emb), 1.0)
    cold_ad = ad_features(np.array([2]), np.array([0.0]), np.array([0.03]), np.array([0.0]))
    a_emb = model.embed_ads(cold_ad, np.array([0]))
    assert np.isfinite(a_emb).all()


def test_training_reduces_loss_and_learns_category_match():
    rng = np.random.default_rng(0)
    n_users, n_ads = 200, 160
    user_cat = rng.integers(0, 16, n_users)
    shares = np.full((n_users, 16), 0.01)
    shares[np.arange(n_users), user_cat] = 0.85
    shares /= shares.sum(axis=1, keepdims=True)
    u_feats = user_features(shares, np.full(n_users, 0.03), np.full(n_users, 3.0))
    ad_cat = np.tile(np.arange(16), n_ads // 16)
    a_feats = ad_features(ad_cat, np.zeros(n_ads), np.full(n_ads, 0.03), np.full(n_ads, 3.0))
    adv = np.zeros(n_ads, dtype=int)
    # Positives: each user clicks ads in their own category.
    pos_users, pos_ads = [], []
    for u in range(n_users):
        matching = np.where(ad_cat == user_cat[u])[0]
        for a in rng.choice(matching, size=4, replace=False):
            pos_users.append(u)
            pos_ads.append(a)
    model = TwoTowerModel.init(n_advertisers=1, seed=2)
    history = model.fit(
        u_feats, a_feats, adv, np.array(pos_users), np.array(pos_ads),
        log_q=np.full(n_ads, np.log(1.0 / n_ads)), epochs=15, batch_size=128,
    )
    assert history[-1] < history[0]
    index = ExactIndex(model.embed_ads(a_feats, adv))
    ids, _ = index.search(model.embed_users(u_feats), k=10)
    match_share = (ad_cat[ids] == user_cat[:, None]).mean()
    assert match_share > 0.8


def test_recall_at_k_hand_computed():
    retrieved = np.array([[1, 2, 3], [4, 5, 6]])
    oracle = np.array([[1, 9, 3], [7, 8, 9]])
    assert recall_at_k(retrieved, oracle) == (2 / 3 + 0.0) / 2
