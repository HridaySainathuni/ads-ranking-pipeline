import numpy as np
import pandas as pd

from adrank.feature_store import FeatureStore
from adrank.features import FEATURE_COLUMNS, view_share


def test_online_and_batch_paths_match(store_dir):
    store = FeatureStore.load(store_dir)
    cands = [(10, 1, 2, 1.5), (11, 1, 0, 0.8), (99, 7, 2, 2.0)]   # ad 99 and advertiser 7 are unknown
    online = store.online_features(user_id=1, hour=21, device="android", candidates=cands)
    rows = pd.DataFrame(cands, columns=["ad_id", "advertiser_id", "category", "bid"])
    rows = rows.assign(user_id=1, hour=21, device="android", slot=0)
    batch = store.feature_frame(rows)[FEATURE_COLUMNS].to_numpy()
    assert np.allclose(online, batch)


def test_unknown_entities_get_priors(store_dir):
    store = FeatureStore.load(store_dir)
    X = store.online_features(user_id=42, hour=0, device="ios", candidates=[(99, 7, 5, 1.0)])
    row = dict(zip(FEATURE_COLUMNS, X[0]))
    assert row["user_ctr_7d"] == row["ad_ctr_7d"] == 0.03
    assert row["user_log_views_7d"] == 0.0
    assert row["user_cat_view_share_7d"] == view_share(0, 0)
