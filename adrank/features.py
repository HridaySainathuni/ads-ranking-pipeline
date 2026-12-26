"""Spark feature pipeline with point-in-time correct aggregates.

Every feature for an impression on day d uses only events from days d-7 through d-1,
so training never sees information that would not exist at serving time.
CTRs are smoothed toward a prior so rare users and ads don't get extreme values.

Two sources feed the features:
- ad impression logs, for click-through rates by user, ad, advertiser, and user x category
- organic content views, for the share of a user's recent views in the ad's category
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession

WINDOW_DAYS = 7
PRIOR_IMPS = 50.0  # strength of the smoothing prior, in impressions
PRIOR_VIEWS = 2.0  # strength of the prior on category view share, in views
N_CATEGORIES = 16

# (feature prefix, key columns)
AGGREGATES = [
    ("user", ["user_id"]),
    ("ad", ["ad_id"]),
    ("advertiser", ["advertiser_id"]),
    ("user_cat", ["user_id", "category"]),   # cross feature: this user's history with this ad category
]

FEATURE_COLUMNS = (
    [f"{p}_ctr_7d" for p, _ in AGGREGATES]
    + [f"{p}_log_imps_7d" for p, _ in AGGREGATES]
    + ["user_cat_view_share_7d", "user_log_views_7d"]
    + ["log_bid", "slot", "is_android", "hour_sin", "hour_cos"]
)


def spark_session(app: str = "adrank") -> SparkSession:
    from pyspark.sql import SparkSession

    return (
        SparkSession.builder.appName(app)
        .master("local[*]")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.driver.memory", "3g")
        .getOrCreate()
    )


def _windowed(daily: DataFrame, keys: list[str], targets: DataFrame) -> DataFrame:
    """For each (keys, day) in targets, sum daily imps and clicks over the previous WINDOW_DAYS days."""
    from pyspark.sql import functions as F

    t = targets.alias("t")
    d = daily.alias("d")
    cond = [F.col(f"t.{k}") == F.col(f"d.{k}") for k in keys] + [
        F.col("d.day") >= F.col("t.day") - WINDOW_DAYS,
        F.col("d.day") <= F.col("t.day") - 1,
    ]
    return (
        t.join(d, cond, "left")
        .groupBy(*[F.col(f"t.{k}").alias(k) for k in keys], F.col("t.day").alias("day"))
        .agg(F.coalesce(F.sum("d.imps"), F.lit(0)).alias("imps"), F.coalesce(F.sum("d.clicks"), F.lit(0)).alias("clicks"))
    )


def view_share(cat_views, user_views):
    """Smoothed share of a user's views in one category. Works on Spark columns and numpy arrays."""
    return (cat_views + PRIOR_VIEWS / N_CATEGORIES) / (user_views + PRIOR_VIEWS)


def _view_features(impressions: DataFrame, views: DataFrame) -> DataFrame:
    from pyspark.sql import functions as F

    daily_uc = views.groupBy("user_id", "category", "day").agg(F.count("*").alias("imps"), F.lit(0).alias("clicks"))
    daily_u = views.groupBy("user_id", "day").agg(F.count("*").alias("imps"), F.lit(0).alias("clicks"))
    uc = _windowed(daily_uc, ["user_id", "category"], impressions.select("user_id", "category", "day").distinct())
    u = _windowed(daily_u, ["user_id"], impressions.select("user_id", "day").distinct())
    joined = uc.withColumnRenamed("imps", "cat_views").drop("clicks").join(
        u.withColumnRenamed("imps", "user_views").drop("clicks"), ["user_id", "day"]
    )
    return joined.select(
        "user_id",
        "category",
        "day",
        view_share(F.col("cat_views"), F.col("user_views")).alias("user_cat_view_share_7d"),
        F.log1p(F.col("user_views")).alias("user_log_views_7d"),
    )


def build_features(impressions: DataFrame, views: DataFrame) -> DataFrame:
    from pyspark.sql import functions as F

    global_ctr = impressions.agg(F.avg("click")).first()[0]
    out = impressions
    for prefix, keys in AGGREGATES:
        daily = impressions.groupBy(*keys, "day").agg(F.count("*").alias("imps"), F.sum("click").alias("clicks"))
        targets = impressions.select(*keys, "day").distinct()
        agg = _windowed(daily, keys, targets)
        agg = agg.select(
            *keys,
            "day",
            ((F.col("clicks") + PRIOR_IMPS * global_ctr) / (F.col("imps") + PRIOR_IMPS)).alias(f"{prefix}_ctr_7d"),
            F.log1p(F.col("imps")).alias(f"{prefix}_log_imps_7d"),
        )
        out = out.join(agg, on=[*keys, "day"], how="left")
    out = out.join(_view_features(impressions, views), on=["user_id", "category", "day"], how="left")
    return out.select(
        "*",
        F.log(F.col("bid")).alias("log_bid"),
        (F.col("device") == "android").cast("int").alias("is_android"),
        F.sin(F.col("hour") / 24.0 * 2 * 3.141592653589793).alias("hour_sin"),
        F.cos(F.col("hour") / 24.0 * 2 * 3.141592653589793).alias("hour_cos"),
    )


def latest_feature_store(impressions: DataFrame, views: DataFrame, as_of_day: int) -> dict[str, DataFrame]:
    """Feature tables as the serving layer would see them on as_of_day (uses days before it)."""
    from pyspark.sql import functions as F

    global_ctr = impressions.agg(F.avg("click")).first()[0]
    window = impressions.where((F.col("day") >= as_of_day - WINDOW_DAYS) & (F.col("day") <= as_of_day - 1))
    tables = {}
    for prefix, keys in AGGREGATES:
        tables[prefix] = window.groupBy(*keys).agg(
            ((F.sum("click") + PRIOR_IMPS * global_ctr) / (F.count("*") + PRIOR_IMPS)).alias(f"{prefix}_ctr_7d"),
            F.log1p(F.count("*")).alias(f"{prefix}_log_imps_7d"),
        )
    recent_views = views.where((F.col("day") >= as_of_day - WINDOW_DAYS) & (F.col("day") <= as_of_day - 1))
    tables["user_views"] = recent_views.groupBy("user_id").agg(F.count("*").alias("user_views"))
    tables["user_cat_views"] = recent_views.groupBy("user_id", "category").agg(F.count("*").alias("cat_views"))
    tables["_global"] = impressions.sparkSession.createDataFrame([(float(global_ctr),)], ["global_ctr"])
    return tables
