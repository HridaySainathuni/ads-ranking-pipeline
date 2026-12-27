"""Multi-objective ranking bench: clicks vs revenue vs diversity tradeoff curve.

Simulated marketplace, simulated conversion model (adrank/world.py true_cvr
and ad_conversion_value are assumptions with known ground truth, not
observed advertiser data). Every arm replays the same request stream
(common random numbers): 20 random candidates per request, ranked with
oracle pCTR/pCVR from the ground-truth models, so the bench grades the
ranking mechanics and the tradeoff weights, not pCTR/pCVR model quality.

Metrics are expected values under the true models, not sampled clicks:
expected clicks sum true CTR by slot, expected conversions sum
pCTR(slot) x pCVR, expected conversion value weights conversions by the
ad's dollar value. Revenue is expected GSP payment: the rerank order is
extended to a 4th candidate, each winner's price per click is the next
candidate's base expected-value score divided by the winner's ranking
pCTR, clipped to [reserve, bid] as in adrank/auction.py, and expected
revenue sums pCTR(slot) x price. Pricing stays on plain eCPM (bid x pCTR)
even when the ranking score carries a conversion weight: advertisers bid
for clicks, so charging them for the platform's conversion bonus would
manufacture revenue out of the pricing rule. The revenue column is then
the honest cost of reordering away from the eCPM slate.

Arms sweep conversion_weight x diversity_penalty, plus category-cap arms
at one operating point. Writes reports/multi_objective.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank.auction import RESERVE_CPC
from adrank.rerank import expected_value_score, rerank
from adrank.world import N_SLOTS, make_world, true_ctr, true_cvr

TOTAL_REQUESTS = 12_000
CANDIDATES = 20
WEIGHTS = [0.0, 0.02, 0.05, 0.1, 0.25]
PENALTIES = [0.0, 0.3, 0.6, 1.0]


def replay(world, stream, **kwargs):
    users, hours, cand, pctr_by_slot, pcvr = stream
    clicks = conversions = conv_value = revenue = 0.0
    distinct_adv = distinct_cat = 0.0
    for i in range(len(users)):
        ads = cand[i]
        order = rerank(
            pctr_by_slot[i, :, 0], world.ad_bid[ads], world.ad_advertiser[ads],
            world.ad_category[ads], n_slots=N_SLOTS + 1,
            pcvr=pcvr[i], conversion_value=world.ad_conversion_value[ads], **kwargs,
        )
        winners, runner = order[:N_SLOTS], order[N_SLOTS]
        base = expected_value_score(pctr_by_slot[i, :, 0], world.ad_bid[ads])  # eCPM pricing
        # GSP on the rerank order: winner in slot s pays off the next
        # candidate in that order (slot s+1's winner, then the runner-up).
        next_base = np.append(base[winners[1:]], base[runner])
        prices = np.clip(next_base / np.maximum(pctr_by_slot[i, winners, 0], 1e-9),
                         RESERVE_CPC, world.ad_bid[ads[winners]])
        p_click = pctr_by_slot[i, winners, np.arange(N_SLOTS)]
        clicks += p_click.sum()
        conversions += (p_click * pcvr[i, winners]).sum()
        conv_value += (p_click * pcvr[i, winners] * world.ad_conversion_value[ads[winners]]).sum()
        revenue += (p_click * prices).sum()
        distinct_adv += len(set(world.ad_advertiser[ads[winners]].tolist()))
        distinct_cat += len(set(world.ad_category[ads[winners]].tolist()))
    n = len(users)
    return {
        "expected_clicks_per_1000_requests": round(clicks / n * 1000, 2),
        "expected_conversions_per_1000_requests": round(conversions / n * 1000, 3),
        "expected_conversion_value_per_1000_requests": round(conv_value / n * 1000, 2),
        "expected_revenue_per_1000_requests": round(revenue / n * 1000, 2),
        "mean_distinct_advertisers_per_slate": round(distinct_adv / n, 4),
        "mean_distinct_categories_per_slate": round(distinct_cat / n, 4),
    }


def main():
    world = make_world(seed=7)
    rng = np.random.default_rng(29)
    users = rng.integers(0, world.n_users, size=TOTAL_REQUESTS)
    hours = rng.integers(0, 24, size=TOTAL_REQUESTS)
    cand = rng.integers(0, world.n_ads, size=(TOTAL_REQUESTS, CANDIDATES))
    pctr_by_slot = np.empty((TOTAL_REQUESTS, CANDIDATES, N_SLOTS))
    for slot in range(N_SLOTS):
        pctr_by_slot[:, :, slot] = true_ctr(
            world, np.repeat(users, CANDIDATES), cand.reshape(-1),
            np.repeat(hours, CANDIDATES),
            np.full(TOTAL_REQUESTS * CANDIDATES, slot),
        ).reshape(TOTAL_REQUESTS, CANDIDATES)
    pcvr = true_cvr(world, np.repeat(users, CANDIDATES), cand.reshape(-1)).reshape(TOTAL_REQUESTS, CANDIDATES)
    stream = (users, hours, cand, pctr_by_slot, pcvr)

    arms = []
    for weight in WEIGHTS:
        for penalty in PENALTIES:
            arm = {"conversion_weight": weight, "diversity_penalty": penalty,
                   "category_penalty": penalty, "max_per_category": None}
            arm.update(replay(world, stream, conversion_weight=weight,
                              diversity_penalty=penalty, category_penalty=penalty))
            arms.append(arm)
            print(arm)
    # Category caps at the middle operating point, on top of the penalty.
    for cap in (1, 2):
        arm = {"conversion_weight": 0.05, "diversity_penalty": 0.3,
               "category_penalty": 0.3, "max_per_category": cap}
        arm.update(replay(world, stream, conversion_weight=0.05, diversity_penalty=0.3,
                          category_penalty=0.3, max_per_category=cap))
        arms.append(arm)
        print(arm)

    baseline = arms[0]
    for arm in arms:
        arm["clicks_vs_baseline_pct"] = round(
            (arm["expected_clicks_per_1000_requests"] / baseline["expected_clicks_per_1000_requests"] - 1) * 100, 2)
        arm["conversions_vs_baseline_pct"] = round(
            (arm["expected_conversions_per_1000_requests"] / baseline["expected_conversions_per_1000_requests"] - 1) * 100, 2)
        arm["revenue_vs_baseline_pct"] = round(
            (arm["expected_revenue_per_1000_requests"] / baseline["expected_revenue_per_1000_requests"] - 1) * 100, 2)

    report = {
        "simulated": True,
        "setup": {
            "world_seed": 7,
            "replay_seed": 29,
            "total_requests": TOTAL_REQUESTS,
            "candidates_per_request": CANDIDATES,
            "n_slots": N_SLOTS,
            "ranking_inputs": "oracle true pCTR (slot 0) and true pCVR; mechanics and weights, not model quality",
            "conversion_model": "true_cvr: logit -2.2 + 1.8*tanh(5*affinity) + ad conversion quality "
                                "N(0,0.7) + 0.3*creative quality; value lognormal median $20, clipped [$1,$200]. "
                                "Simulated assumption, not observed data.",
            "score": "pCTR * (bid + conversion_weight * pCVR * conversion_value); weight 0 is eCPM",
            "diversity": "MMR greedy, base * (1-penalty)**same_advertiser * (1-category_penalty)**same_category; "
                         "category_penalty set equal to diversity_penalty in the sweep",
            "metrics": "expected values under the true models, not sampled clicks/conversions",
            "pricing": "GSP on plain eCPM along the rerank order extended to a runner-up, price clipped to [reserve, bid]; conversion weight reorders but does not inflate prices",
            "baseline": "conversion_weight 0, penalty 0 (plain eCPM)",
        },
        "arms": arms,
    }
    out = Path("reports/multi_objective.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["setup"], indent=2))


if __name__ == "__main__":
    main()
