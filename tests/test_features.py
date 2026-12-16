import pytest

from adrank import features

pytestmark = pytest.mark.spark


def test_features_only_use_past_days(spark):
    # One user and one ad. Every impression on day 3 is clicked, nothing else is.
    rows = [(d, 0, 0, 0, 0, "ios", 0, 1.0, 12, int(d == 3)) for d in range(6) for _ in range(10)]
    cols = ["day", "user_id", "ad_id", "advertiser_id", "category", "device", "slot", "bid", "hour", "click"]
    imps = spark.createDataFrame(rows, cols)
    views = spark.createDataFrame([(d, 0, 0) for d in range(6)], ["day", "user_id", "category"])

    out = features.build_features(imps, views).select("day", "ad_ctr_7d").distinct().toPandas()
    ctr = dict(zip(out["day"], out["ad_ctr_7d"]))
    prior = features.PRIOR_IMPS * (10 / 60)  # global CTR is 10 clicks over 60 impressions
    # Day 3 sees days 0-2: 30 impressions, no clicks. Its own clicks are not visible yet.
    assert ctr[3] == pytest.approx(prior / (30 + features.PRIOR_IMPS))
    # Day 4 sees days 0-3, including the 10 clicks from day 3.
    assert ctr[4] == pytest.approx((10 + prior) / (40 + features.PRIOR_IMPS))


def test_feature_columns_are_all_produced(spark):
    rows = [(1, 0, 0, 0, 0, "android", 1, 2.0, 20, 0)]
    cols = ["day", "user_id", "ad_id", "advertiser_id", "category", "device", "slot", "bid", "hour", "click"]
    imps = spark.createDataFrame(rows, cols)
    views = spark.createDataFrame([(0, 0, 0)], ["day", "user_id", "category"])
    out = features.build_features(imps, views).toPandas()
    assert set(features.FEATURE_COLUMNS) <= set(out.columns)
    assert out[features.FEATURE_COLUMNS].notna().all().all()
