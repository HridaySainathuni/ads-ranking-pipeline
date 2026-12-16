"""Ad ranking and pricing.

Ads are ranked by expected cost per thousand impressions (eCPM = pCTR x bid x 1000).
Winners pay the generalized second price per click: the lowest bid that would still
keep their slot, which is next_ecpm / own_pctr, capped at their own bid.
"""
from __future__ import annotations

import numpy as np

RESERVE_CPC = 0.05


def run_auction(pctr: np.ndarray, bid: np.ndarray, n_slots: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (winner indices in slot order, cost per click for each winner)."""
    ecpm = pctr * bid
    order = np.argsort(-ecpm, kind="stable")
    winners = order[:n_slots]
    prices = np.empty(len(winners))
    for i, w in enumerate(winners):
        nxt = order[i + 1] if i + 1 < len(order) else None
        floor = ecpm[nxt] / pctr[w] if nxt is not None and pctr[w] > 0 else RESERVE_CPC
        prices[i] = float(np.clip(floor, RESERVE_CPC, bid[w]))
    return winners, prices


def rank_batch(pctr: np.ndarray, bid: np.ndarray, n_slots: int) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized auction over many requests at once. Inputs have shape (requests, candidates)."""
    ecpm = pctr * bid
    order = np.argsort(-ecpm, axis=1, kind="stable")
    winners = order[:, :n_slots]
    runners = order[:, 1 : n_slots + 1]
    win_ecpm_next = np.take_along_axis(ecpm, runners, axis=1)
    win_pctr = np.take_along_axis(pctr, winners, axis=1)
    win_bid = np.take_along_axis(bid, winners, axis=1)
    prices = np.clip(win_ecpm_next / np.maximum(win_pctr, 1e-9), RESERVE_CPC, win_bid)
    return winners, prices
