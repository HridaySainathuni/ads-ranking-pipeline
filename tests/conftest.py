import numpy as np
import pandas as pd
import pytest

from adrank import world
from adrank.features import FEATURE_COLUMNS


@pytest.fixture(scope="session")
def spark():
    from adrank.features import spark_session

    session = spark_session("adrank-tests")
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture(scope="session")
def small_world():
    return world.make_world(n_users=500, n_ads=200, n_advertisers=20, seed=3)


@pytest.fixture
def feature_frame():
    """A small random feature table with a click label that depends on two features."""
    rng = np.random.default_rng(0)
    n = 4_000
    df = pd.DataFrame(rng.random((n, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    logit = -3 + 3 * df["user_cat_view_share_7d"] + 2 * df["ad_ctr_7d"]
    df["click"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


@pytest.fixture
def store_dir(tmp_path):
    """A tiny online feature store on disk: one known user, two known ads."""
    store = tmp_path / "feature_store"
    store.mkdir()
    tables = {
        "user": {"user_id": [1], "user_ctr_7d": [0.05], "user_log_imps_7d": [2.0]},
        "ad": {"ad_id": [10, 11], "ad_ctr_7d": [0.02, 0.08], "ad_log_imps_7d": [3.0, 3.0]},
        "advertiser": {"advertiser_id": [1], "advertiser_ctr_7d": [0.03], "advertiser_log_imps_7d": [4.0]},
        "user_cat": {"user_id": [1], "category": [2], "user_cat_ctr_7d": [0.1], "user_cat_log_imps_7d": [1.0]},
        "user_views": {"user_id": [1], "user_views": [20]},
        "user_cat_views": {"user_id": [1], "category": [2], "cat_views": [12]},
        "_global": {"global_ctr": [0.03]},
    }
    for name, cols in tables.items():
        pd.DataFrame(cols).to_parquet(store / f"{name}.parquet")
    return store
