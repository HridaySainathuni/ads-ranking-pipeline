"""Simulated online A/B test.

Offline metrics say which model predicts clicks better. They do not say whether
ranking with it makes more money or gets more clicks, because ranking changes which
ads people see. The simulated world knows the true click probability of every ad,
so this module runs the experiment the way production would:

1. Users are split into control and treatment by hashing their id.
2. Control ranks candidates by bid x historical ad CTR. Treatment ranks by bid x model pCTR.
3. Clicks are drawn from the true click model, including position bias.
4. Metrics are computed per user, since the user is the unit of randomization.

Analysis includes a sample ratio mismatch check, CUPED variance reduction using each
user's content views in the week before the experiment, and confidence intervals on
the relative lift.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from adrank.assignment import assign_arm
from adrank.auction import rank_batch
from adrank.feature_store import FeatureStore
from adrank.world import DEVICES, N_SLOTS, World, true_ctr

N_CANDIDATES = 20


@dataclass
class Simulation:
    users: pd.DataFrame  # one row per user: arm, requests, impressions, clicks, revenue, pre_views


def simulate(
    world: World,
    store: FeatureStore,
    treatment_scorer,
    pre_views: pd.Series,
    n_requests: int = 60_000,
    seed: int = 23,
    aa: bool = False,
) -> Simulation:
    """Serve n_requests through both arms and draw clicks from the true model.

    treatment_scorer maps a feature frame to pCTR. With aa=True both arms use the
    control policy, which checks that the analysis does not find effects that are not there.
    """
    rng = np.random.default_rng(seed)
    user = rng.integers(0, world.n_users, size=n_requests)
    hour = rng.integers(0, 24, size=n_requests)
    cand = rng.integers(0, world.n_ads, size=(n_requests, N_CANDIDATES))

    rows = pd.DataFrame(
        {
            "user_id": np.repeat(user, N_CANDIDATES),
            "ad_id": cand.reshape(-1),
            "advertiser_id": world.ad_advertiser[cand.reshape(-1)],
            "category": world.ad_category[cand.reshape(-1)],
            "bid": world.ad_bid[cand.reshape(-1)],
            "slot": 0,
            "device": DEVICES[world.user_device[np.repeat(user, N_CANDIDATES)]],
            "hour": np.repeat(hour, N_CANDIDATES),
        }
    )
    feats = store.feature_frame(rows)
    control_p = feats["ad_ctr_7d"].to_numpy().reshape(n_requests, N_CANDIDATES)
    treat_p = control_p if aa else treatment_scorer(feats).reshape(n_requests, N_CANDIDATES)

    arm_of_user = np.array([assign_arm(u) for u in range(world.n_users)])
    is_treat = arm_of_user[user] == "treatment"
    pctr = np.where(is_treat[:, None], treat_p, control_p)
    bid = world.ad_bid[cand]

    winners, prices = rank_batch(pctr, bid, N_SLOTS)
    shown = np.take_along_axis(cand, winners, axis=1)
    slots = np.broadcast_to(np.arange(N_SLOTS), shown.shape)
    p_click = true_ctr(world, np.repeat(user, N_SLOTS), shown.reshape(-1), np.repeat(hour, N_SLOTS), slots.reshape(-1))
    clicks = (rng.random(p_click.shape) < p_click).reshape(shown.shape)
    revenue = (clicks * prices).sum(axis=1)

    per_request = pd.DataFrame({"user_id": user, "clicks": clicks.sum(axis=1), "revenue": revenue})
    users = per_request.groupby("user_id").agg(
        requests=("clicks", "size"), clicks=("clicks", "sum"), revenue=("revenue", "sum")
    )
    users["impressions"] = users["requests"] * N_SLOTS
    users["arm"] = arm_of_user[users.index.to_numpy()]
    users["pre_views"] = pre_views.reindex(users.index).fillna(0).to_numpy()
    return Simulation(users.reset_index())


def srm_pvalue(n_control: int, n_treatment: int, expected_share: float = 0.5) -> float:
    """Chi-square test that the arms got the expected share of users."""
    total = n_control + n_treatment
    expected = [total * (1 - expected_share), total * expected_share]
    return float(stats.chisquare([n_control, n_treatment], expected).pvalue)


def cuped(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Remove the part of y explained by a pre-experiment covariate x."""
    var_x = np.var(x)
    if var_x == 0:
        return y
    theta = np.cov(y, x)[0, 1] / var_x
    return y - theta * (x - x.mean())


def lift(control: np.ndarray, treatment: np.ndarray) -> dict[str, float]:
    """Relative lift in the mean with a 95% delta-method confidence interval and Welch p-value."""
    mc, mt = control.mean(), treatment.mean()
    se_c2 = control.var(ddof=1) / len(control)
    se_t2 = treatment.var(ddof=1) / len(treatment)
    rel = mt / mc - 1
    se_rel = np.sqrt(se_t2 / mc**2 + se_c2 * mt**2 / mc**4)
    p = stats.ttest_ind(treatment, control, equal_var=False).pvalue
    return {
        "control_mean": float(mc),
        "treatment_mean": float(mt),
        "relative_lift": float(rel),
        "ci_low": float(rel - 1.96 * se_rel),
        "ci_high": float(rel + 1.96 * se_rel),
        "p_value": float(p),
    }


def ratio_lift(num_c, den_c, num_t, den_t) -> dict[str, float]:
    """Lift in a ratio metric such as CTR (clicks / impressions), per-user delta method."""

    def ratio_and_var(num, den):
        n = len(num)
        mn, md = num.mean(), den.mean()
        r = mn / md
        cov = np.cov(num, den)
        var = (cov[0, 0] - 2 * r * cov[0, 1] + r**2 * cov[1, 1]) / (md**2 * n)
        return r, var

    rc, vc = ratio_and_var(num_c, den_c)
    rt, vt = ratio_and_var(num_t, den_t)
    rel = rt / rc - 1
    se_rel = np.sqrt(vt / rc**2 + vc * rt**2 / rc**4)
    z = (rt - rc) / np.sqrt(vt + vc)
    return {
        "control_mean": float(rc),
        "treatment_mean": float(rt),
        "relative_lift": float(rel),
        "ci_low": float(rel - 1.96 * se_rel),
        "ci_high": float(rel + 1.96 * se_rel),
        "p_value": float(2 * stats.norm.sf(abs(z))),
    }


def analyze(sim: Simulation) -> dict:
    u = sim.users
    c, t = u[u["arm"] == "control"], u[u["arm"] == "treatment"]
    revenue = lift(c["revenue"].to_numpy(), t["revenue"].to_numpy())
    y_all = cuped(u["clicks"].to_numpy(float), u["pre_views"].to_numpy(float))
    is_t = (u["arm"] == "treatment").to_numpy()
    clicks_raw = lift(c["clicks"].to_numpy(float), t["clicks"].to_numpy(float))
    clicks_cuped = lift(y_all[~is_t], y_all[is_t])
    ctr = ratio_lift(
        c["clicks"].to_numpy(float), c["impressions"].to_numpy(float),
        t["clicks"].to_numpy(float), t["impressions"].to_numpy(float),
    )
    return {
        "users": {"control": int(len(c)), "treatment": int(len(t))},
        "srm_p_value": srm_pvalue(len(c), len(t)),
        "ctr": ctr,
        "revenue_per_user": revenue,
        "clicks_per_user": clicks_raw,
        "clicks_per_user_cuped": clicks_cuped,
        "cuped_variance_reduction": float(1 - np.var(y_all) / np.var(u["clicks"].to_numpy(float))),
    }
