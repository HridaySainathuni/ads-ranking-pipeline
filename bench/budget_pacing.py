"""Budget pacing bench: paced vs unpaced spend over one simulated day.

Simulated marketplace, simulated budgets. Budgets are calibrated from a pilot
unpaced day on a different seed: each advertiser's daily budget is 55% of its
pilot-day spend (floored at the 25th percentile of positive budgets), so a
stated share of budgets bind on the replayed day. That calibration is an
assumption to make pacing bind, not observed advertiser behaviour.

Arms replay the same request stream (common random numbers): unpaced (hard
budget stop only, gain 0) and two controller gains. Writes
reports/budget_pacing.json with spend-by-hour curves, exhaustion times,
clicks, revenue, revenue and clicks per dollar, peak-hour spend share, and
spend-curve variance against the traffic-weighted target.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank.pacing import simulate_day, traffic_weights
from adrank.world import make_world

TOTAL_REQUESTS = 24_000
BUDGET_FRACTION_OF_PILOT = 0.55
GAINS = [2.0, 6.0]
PEAK_HOURS = list(range(18, 23))  # 18:00-22:59


def summarize(name, result, budgets):
    weights = traffic_weights()
    share = result.spent_by_hour / result.total_spend
    ratio = share / weights
    exhausted = ~np.isnan(result.exhaustion_hour)
    return {
        "arm": name,
        "total_spend": round(result.total_spend, 2),
        "total_clicks": result.total_clicks,
        "revenue": round(result.total_spend, 2),
        "revenue_per_dollar_of_budget": round(result.total_spend / budgets.sum(), 4),
        "clicks_per_dollar_spent": round(result.total_clicks / result.total_spend, 4),
        "spend_by_hour": [round(float(x), 2) for x in result.spent_by_hour],
        "spend_share_by_hour": [round(float(x), 4) for x in share],
        "spend_curve_variance_vs_target": round(float(np.var(ratio)), 4),
        "spend_curve_cv_vs_target": round(float(np.std(ratio) / np.mean(ratio)), 4),
        "peak_hour_spend_share": round(float(share[PEAK_HOURS].sum()), 4),
        "advertisers_exhausted": int(exhausted.sum()),
        "median_exhaustion_hour": (
            round(float(np.nanmedian(result.exhaustion_hour)), 2) if exhausted.any() else None
        ),
        "mean_final_multiplier": round(float(np.mean(result.final_multiplier)), 4),
        "max_budget_overspend": round(float(np.max(result.spent_by_advertiser - budgets)), 6),
    }


def main():
    world = make_world(seed=7)
    n_advertisers = int(world.ad_advertiser.max()) + 1

    pilot = simulate_day(world, budgets=np.full(n_advertisers, np.inf), gain=0.0,
                         total_requests=TOTAL_REQUESTS, seed=101)
    budgets = BUDGET_FRACTION_OF_PILOT * pilot.spent_by_advertiser
    floor = float(np.percentile(budgets[budgets > 0], 25))
    budgets = np.maximum(budgets, floor)

    arms = [summarize("unpaced_hard_stop_only",
                      simulate_day(world, budgets=budgets, gain=0.0,
                                   total_requests=TOTAL_REQUESTS, seed=29), budgets)]
    for gain in GAINS:
        arms.append(summarize(f"paced_gain_{gain:g}",
                              simulate_day(world, budgets=budgets, gain=gain,
                                           total_requests=TOTAL_REQUESTS, seed=29), budgets))

    report = {
        "simulated": True,
        "setup": {
            "world_seed": 7,
            "replay_seed": 29,
            "pilot_seed": 101,
            "total_requests": TOTAL_REQUESTS,
            "candidates_per_request": 20,
            "n_advertisers": n_advertisers,
            "budget_rule": (
                f"{BUDGET_FRACTION_OF_PILOT:.0%} of pilot unpaced day spend per advertiser, "
                "floored at the 25th percentile of positive budgets"
            ),
            "total_daily_budget": round(float(budgets.sum()), 2),
            "median_daily_budget": round(float(np.median(budgets)), 2),
            "traffic_weights_by_hour": [round(float(x), 4) for x in traffic_weights()],
            "peak_hours": PEAK_HOURS,
            "controller": "multiplicative bid shading, multiplier in [0.02, 1.0], "
                          "updated every 100 requests against traffic-weighted target curve",
            "pricing": "GSP on shaded bids; winner pays at most its shaded bid, "
                       "at or below its unshaded max CPC; charges capped at remaining budget",
        },
        "arms": arms,
    }
    out = Path("reports/budget_pacing.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
