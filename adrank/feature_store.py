"""In-memory online feature store.

The Spark pipeline writes one Parquet table per aggregate. At serving time those
tables are loaded into memory with two access paths:

- feature_frame: vectorized lookups for large batches (the offline A/B simulation).
- online_features: plain dictionary lookups for one request, which is much faster
  than building a DataFrame when there are only a few dozen candidates.

Both paths produce identical features, and a test checks that.
Missing entities fall back to the prior (global CTR, zero impressions or views), the
same values the offline pipeline computes for an entity with no history.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from adrank.features import AGGREGATES, FEATURE_COLUMNS, view_share


class FeatureStore:
    def __init__(self, tables: dict[str, pd.DataFrame], global_ctr: float):
        self.global_ctr = global_ctr
        self.user_views = tables["user_views"].set_index("user_id")["user_views"]
        self.user_cat_views = tables["user_cat_views"].set_index(["user_id", "category"])["cat_views"]
        self._dicts: dict[str, dict] = {}
        self.tables = {}
        for prefix, keys in AGGREGATES:
            df = tables[prefix]
            index = pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else pd.Index(df[keys[0]])
            self.tables[prefix] = (keys, df.set_axis(index)[[f"{prefix}_ctr_7d", f"{prefix}_log_imps_7d"]])
            values = df[[f"{prefix}_ctr_7d", f"{prefix}_log_imps_7d"]].to_numpy()
            ids = df[keys].itertuples(index=False, name=None) if len(keys) > 1 else df[keys[0]].tolist()
            self._dicts[prefix] = dict(zip(ids, map(tuple, values)))
        self._user_views = self.user_views.to_dict()
        self._user_cat_views = self.user_cat_views.to_dict()

    @classmethod
    def load(cls, directory: Path) -> "FeatureStore":
        names = [p for p, _ in AGGREGATES] + ["user_views", "user_cat_views"]
        tables = {name: pd.read_parquet(directory / f"{name}.parquet") for name in names}
        global_ctr = float(pd.read_parquet(directory / "_global.parquet")["global_ctr"].iloc[0])
        return cls(tables, global_ctr)

    def feature_frame(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Build model features for rows with user_id, ad_id, advertiser_id, category, bid, slot, device, hour."""
        out = pd.DataFrame(index=rows.index)
        for prefix, (keys, table) in self.tables.items():
            idx = pd.MultiIndex.from_frame(rows[keys]) if len(keys) > 1 else pd.Index(rows[keys[0]])
            looked = table.reindex(idx)
            out[f"{prefix}_ctr_7d"] = looked[f"{prefix}_ctr_7d"].fillna(self.global_ctr).to_numpy()
            out[f"{prefix}_log_imps_7d"] = looked[f"{prefix}_log_imps_7d"].fillna(0.0).to_numpy()
        user_views = self.user_views.reindex(rows["user_id"]).fillna(0).to_numpy()
        cat_views = self.user_cat_views.reindex(pd.MultiIndex.from_frame(rows[["user_id", "category"]])).fillna(0).to_numpy()
        out["user_cat_view_share_7d"] = view_share(cat_views, user_views)
        out["user_log_views_7d"] = np.log1p(user_views)
        out["log_bid"] = np.log(rows["bid"].to_numpy())
        out["slot"] = rows["slot"].to_numpy()
        out["is_android"] = (rows["device"].to_numpy() == "android").astype(int)
        angle = rows["hour"].to_numpy() / 24.0 * 2 * np.pi
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)
        return out[FEATURE_COLUMNS]

    def online_features(self, user_id: int, hour: int, device: str, candidates: list[tuple[int, int, int, float]]) -> np.ndarray:
        """Features for one request. candidates holds (ad_id, advertiser_id, category, bid); every ad is scored at slot 0."""
        default = (self.global_ctr, 0.0)
        user = self._dicts["user"].get(user_id, default)
        user_views = self._user_views.get(user_id, 0)
        angle = hour / 24.0 * 2 * np.pi
        context = [np.log1p(user_views), 0.0, float(device == "android"), np.sin(angle), np.cos(angle)]
        rows = []
        for ad_id, advertiser_id, category, bid in candidates:
            ad = self._dicts["ad"].get(ad_id, default)
            adv = self._dicts["advertiser"].get(advertiser_id, default)
            uc = self._dicts["user_cat"].get((user_id, category), default)
            share = view_share(self._user_cat_views.get((user_id, category), 0), user_views)
            rows.append([user[0], ad[0], adv[0], uc[0], user[1], ad[1], adv[1], uc[1], share, context[0], np.log(bid), *context[1:]])
        return np.asarray(rows, dtype=np.float64)
