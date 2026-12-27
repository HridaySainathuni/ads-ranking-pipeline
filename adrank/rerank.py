"""Multi-objective ranking and diversity re-ranking (issue #10).

Ranking used to optimize one objective: eCPM = bid x pCTR
(``adrank/auction.py``). This module adds a second objective and slate-level
diversity, with every tradeoff weight explicit:

- Base score is expected value per impression,
  ``pCTR * (bid + conversion_weight * pCVR * conversion_value)``.
  ``conversion_weight`` is dimensionless. At 0 the score is exactly eCPM.
  At 1 the platform counts a dollar of expected post-click conversion value
  the same as a dollar of bid. That can double count, because a rational
  bid already reflects conversion value; the weight is the knob that says
  how much extra the platform pushes conversions beyond what bids say, and
  the bench sweeps it instead of asserting a value.
- Diversity is MMR-style greedy slate construction: each next slot picks
  the candidate maximizing ``base * (1 - penalty) ** same_advertiser_count
  * (1 - category_penalty) ** same_category_count`` over the slots already
  filled. The penalty is multiplicative so it is scale-free across eCPM
  magnitudes. Penalty 0 reproduces the base-score order exactly; penalty 1
  zeroes a repeat advertiser, so no advertiser repeats while a positive
  alternative exists.
- Category and advertiser caps are hard constraints on top of the penalty:
  a candidate at its cap is skipped while any under-cap candidate remains.
  Caps relax only when the slate cannot otherwise be filled, so a slate
  always fills when enough candidates exist. That relaxation is stated
  here rather than hidden: a cap is a preference with a floor of filled
  slots, not a promise to show empty slots.

Ties break by higher base score, then lower candidate index, so the order
is deterministic and a strictly dominated duplicate (same advertiser and
category, lower base score) never jumps above its original.

Everything graded against this module is simulated: pCVR and conversion
value come from the ground-truth conversion model in ``adrank/world.py``,
an assumption, not observed advertiser data. No learned slate ranking, no
user-level long-term value, no real conversion attribution.
"""
from __future__ import annotations

import numpy as np


def expected_value_score(
    pctr: np.ndarray,
    bid: np.ndarray,
    pcvr: np.ndarray | None = None,
    conversion_value: np.ndarray | None = None,
    conversion_weight: float = 0.0,
) -> np.ndarray:
    """Expected value per impression. Weight 0 is exactly eCPM = pCTR x bid."""
    pctr = np.asarray(pctr, dtype=float)
    bid = np.asarray(bid, dtype=float)
    if conversion_weight < 0:
        raise ValueError("conversion_weight must be >= 0")
    if conversion_weight == 0:
        return pctr * bid
    if pcvr is None or conversion_value is None:
        raise ValueError("pcvr and conversion_value are required when conversion_weight > 0")
    return pctr * (bid + conversion_weight * np.asarray(pcvr, dtype=float) * np.asarray(conversion_value, dtype=float))


def rerank(
    pctr: np.ndarray,
    bid: np.ndarray,
    advertiser: np.ndarray,
    category: np.ndarray,
    n_slots: int = 3,
    pcvr: np.ndarray | None = None,
    conversion_value: np.ndarray | None = None,
    conversion_weight: float = 0.0,
    diversity_penalty: float = 0.0,
    category_penalty: float = 0.0,
    max_per_advertiser: int | None = None,
    max_per_category: int | None = None,
) -> np.ndarray:
    """Return candidate indices in slot order, greedily, MMR-style.

    With conversion_weight, both penalties at 0 and no caps, this is the
    plain eCPM order of ``adrank.auction.run_auction`` (stable on ties).
    """
    pctr = np.asarray(pctr, dtype=float)
    advertiser = np.asarray(advertiser)
    category = np.asarray(category)
    n = len(pctr)
    if not (len(bid) == len(advertiser) == len(category) == n):
        raise ValueError("pctr, bid, advertiser, and category must have the same length")
    if n_slots < 1:
        raise ValueError("n_slots must be >= 1")
    for name, penalty in (("diversity_penalty", diversity_penalty), ("category_penalty", category_penalty)):
        if not 0.0 <= penalty <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
    for name, cap in (("max_per_advertiser", max_per_advertiser), ("max_per_category", max_per_category)):
        if cap is not None and cap < 1:
            raise ValueError(f"{name} must be >= 1 or None")

    base = expected_value_score(pctr, bid, pcvr, conversion_value, conversion_weight)
    chosen: list[int] = []
    adv_count: dict = {}
    cat_count: dict = {}

    for _ in range(min(n_slots, n)):
        best = None
        best_key = None
        # Two passes: caps enforced first, relaxed only if nothing is eligible.
        for enforce_caps in (True, False):
            for i in range(n):
                if i in chosen:
                    continue
                if enforce_caps:
                    if max_per_advertiser is not None and adv_count.get(advertiser[i], 0) >= max_per_advertiser:
                        continue
                    if max_per_category is not None and cat_count.get(category[i], 0) >= max_per_category:
                        continue
                adjusted = base[i]
                adjusted *= (1.0 - diversity_penalty) ** adv_count.get(advertiser[i], 0)
                adjusted *= (1.0 - category_penalty) ** cat_count.get(category[i], 0)
                key = (adjusted, base[i], -i)
                if best_key is None or key > best_key:
                    best, best_key = i, key
            if best is not None:
                break
        chosen.append(best)
        adv_count[advertiser[best]] = adv_count.get(advertiser[best], 0) + 1
        cat_count[category[best]] = cat_count.get(category[best], 0) + 1
    return np.array(chosen, dtype=int)
