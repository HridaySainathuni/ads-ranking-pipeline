"""Shadow scoring and canary rollout for a candidate ranking model.

Two deployment stages sit between "trained offline" and "serving everyone":

- Shadow: the candidate scores the same requests as the champion, but its
  scores never reach the auction. Placements are the champion's, unchanged.
  What shadow buys is disagreement data on live-shaped traffic (how far the
  candidate's pCTR and placements sit from the champion's) before any user
  sees the candidate. The cost is real: every shadowed request pays for a
  second scoring pass, so the added latency is measured, not assumed away.
- Canary: a stated share of users is routed to the candidate by a salted
  hash of the user id, the same deterministic scheme as
  adrank/assignment.py but salted with the candidate version, so canary
  membership is independent of the A/B experiment arm and a given user
  stays on one model while the share ramps. Raising the share only adds
  users: membership at 5% is a subset of membership at 10%, because the
  bucket does not move, only the cutoff does.

Rollback is a switch on the controller, not a redeploy. Flipping it (by
hand, or automatically when canary calibration alerts under the thresholds
in adrank/drift.py) routes every user back to the champion and stops
shadow scoring. The state stays rolled back until an operator explicitly
starts a new shadow or canary; health checks never resurrect a candidate
on their own.

This module is the routing and measurement layer only; scorers are
callables the caller supplies. adrank/registry.py keeps the versions and
pointers, and adrank/serving.py wires this controller into /rank,
restoring the persisted deployment state on startup. All bench numbers
for it come from simulated requests, like the rest of this project.
"""
from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from adrank.auction import run_auction
from adrank.drift import DEFAULT_THRESHOLDS, DriftThresholds, calibration_summary

Scorer = Callable[[np.ndarray], np.ndarray]

CHAMPION = "champion"
CANDIDATE = "candidate"


def canary_bucket(user_id: int, candidate_version: str) -> float:
    """Deterministic bucket in [0, 1) for one user and candidate version.

    Salted with the candidate version, so a new candidate reshuffles who is
    in its canary instead of always exposing the same users first, and
    independent of the experiment salt in adrank/assignment.py.
    """
    if not candidate_version:
        raise ValueError("candidate_version must not be empty")
    digest = hashlib.sha256(f"canary:{candidate_version}:{user_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def in_canary(user_id: int, candidate_version: str, share: float) -> bool:
    """True when the user's bucket falls under the canary share cutoff."""
    if not 0.0 <= share <= 1.0:
        raise ValueError("share must be between 0 and 1")
    return canary_bucket(user_id, candidate_version) < share


def _validate_scores(scores, n_candidates: int, name: str) -> np.ndarray:
    arr = np.asarray(scores, dtype=float).ravel()
    if len(arr) != n_candidates:
        raise ValueError(f"{name} scorer returned {len(arr)} scores for {n_candidates} candidates")
    if not np.all(np.isfinite(arr)) or np.any((arr < 0) | (arr > 1)):
        raise ValueError(f"{name} scorer must return finite probabilities between 0 and 1")
    return arr


def disagreement(champion_pctr, candidate_pctr, bid, n_slots: int) -> dict:
    """How far the candidate sits from the champion on one request.

    Score disagreement (mean, p95, and max absolute pCTR difference, plus
    the signed mean so systematic over- or under-prediction is visible) and
    placement disagreement: the share of auction slots both models fill
    with the same ad, and whether the top slot agrees. Placement overlap is
    what users would actually notice; score diff alone overstates the
    change when both models rank the same ads first.
    """
    champion = np.asarray(champion_pctr, dtype=float).ravel()
    candidate = np.asarray(candidate_pctr, dtype=float).ravel()
    bid = np.asarray(bid, dtype=float).ravel()
    if not (len(champion) == len(candidate) == len(bid)) or len(champion) == 0:
        raise ValueError("champion, candidate, and bid must be non-empty and the same length")
    if not 1 <= n_slots <= len(champion):
        raise ValueError("n_slots must be between 1 and the number of candidates")
    diff = candidate - champion
    champion_winners, _ = run_auction(champion, bid, n_slots)
    candidate_winners, _ = run_auction(candidate, bid, n_slots)
    overlap = len(set(champion_winners.tolist()) & set(candidate_winners.tolist()))
    return {
        "mean_abs_pctr_diff": float(np.mean(np.abs(diff))),
        "p95_abs_pctr_diff": float(np.percentile(np.abs(diff), 95)),
        "max_abs_pctr_diff": float(np.max(np.abs(diff))),
        "mean_signed_pctr_diff": float(np.mean(diff)),
        "placement_overlap": overlap / n_slots,
        "top1_agree": bool(champion_winners[0] == candidate_winners[0]),
    }


def latency_summary(latencies_ms: Sequence[float]) -> dict:
    """p50/p95/p99/mean of a latency sample, in milliseconds."""
    arr = np.asarray(latencies_ms, dtype=float).ravel()
    if len(arr) == 0 or not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError("latencies_ms must be non-empty, finite, and non-negative")
    return {
        "n": len(arr),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(np.max(arr)),
    }


@dataclass
class RankOutcome:
    """One routed request: what served, and what the other model would have done."""

    served_by: str  # CHAMPION or CANDIDATE
    shadow_scored: bool
    winners: np.ndarray
    prices: np.ndarray
    served_pctr: np.ndarray
    disagreement: dict | None  # None when only one model scored
    champion_latency_ms: float | None
    candidate_latency_ms: float | None
    total_latency_ms: float


@dataclass
class DeploymentController:
    """Shadow/canary state for one candidate version against the champion.

    State transitions are explicit method calls an operator (or the health
    check) makes: enable_shadow, start_canary / set_canary_share, rollback.
    There is no background thread. The controller itself holds no
    persistence; adrank/serving.py persists its state to the registry on
    every transition and restores it on startup.
    """

    candidate_version: str
    champion_version: str = "champion"
    shadow_enabled: bool = False
    canary_share: float = 0.0
    rolled_back: bool = False
    rollback_reason: str | None = None
    thresholds: DriftThresholds = DEFAULT_THRESHOLDS
    min_health_samples: int = 1000
    _clock: Callable[[], float] = field(default=time.perf_counter, repr=False)

    def __post_init__(self) -> None:
        if not self.candidate_version:
            raise ValueError("candidate_version must not be empty")
        if not 0.0 <= self.canary_share <= 1.0:
            raise ValueError("canary_share must be between 0 and 1")
        if self.min_health_samples < 1:
            raise ValueError("min_health_samples must be at least 1")

    @property
    def mode(self) -> str:
        if self.rolled_back:
            return "rolled_back"
        if self.canary_share > 0:
            return "canary"
        if self.shadow_enabled:
            return "shadow"
        return "champion_only"

    def enable_shadow(self) -> None:
        """Start (or resume) shadow scoring; clears a previous rollback."""
        self.shadow_enabled = True
        self.rolled_back = False
        self.rollback_reason = None

    def start_canary(self, share: float) -> None:
        """Route `share` of users to the candidate; clears a previous rollback."""
        self.set_canary_share(share)
        self.rolled_back = False
        self.rollback_reason = None

    def set_canary_share(self, share: float) -> None:
        if not 0.0 < share <= 1.0:
            raise ValueError("canary share must be in (0, 1]; use rollback() to stop a canary")
        self.canary_share = share

    def rollback(self, reason: str) -> None:
        """The rollback switch: everyone back to the champion, shadow off."""
        self.rolled_back = True
        self.rollback_reason = reason
        self.canary_share = 0.0
        self.shadow_enabled = False

    def reset_to_champion_only(self) -> None:
        """Back to plain champion serving, clearing any rollback. Distinct from
        rollback: nothing went wrong, the candidate is simply not deployed."""
        self.rolled_back = False
        self.rollback_reason = None
        self.canary_share = 0.0
        self.shadow_enabled = False

    def route(self, user_id: int) -> str:
        """Which model serves this user. Shadow never changes the answer."""
        if self.rolled_back or self.canary_share == 0.0:
            return CHAMPION
        return CANDIDATE if in_canary(user_id, self.candidate_version, self.canary_share) else CHAMPION

    def rank(
        self,
        user_id: int,
        features: np.ndarray,
        bid,
        n_slots: int,
        champion_scorer: Scorer,
        candidate_scorer: Scorer,
    ) -> RankOutcome:
        """Score and auction one request under the current deployment state.

        The serving model's scores run the auction. The other model scores
        too when shadow is on (champion-served users) or when the candidate
        serves (so disagreement against the champion counterfactual is
        still recorded); that second pass is timed separately, which is
        where the latency cost of shadow/canary measurement shows up.
        """
        bid = np.asarray(bid, dtype=float).ravel()
        if len(bid) == 0 or not np.all(np.isfinite(bid)) or np.any(bid <= 0):
            raise ValueError("bid must be non-empty, finite, and positive")
        if not 1 <= n_slots <= len(bid):
            raise ValueError("n_slots must be between 1 and the number of candidates")

        served_by = self.route(user_id)
        score_candidate = served_by == CANDIDATE or (self.shadow_enabled and not self.rolled_back)
        # The champion always scores: it serves, or it is the counterfactual
        # a canary placement is compared against.
        total_start = self._clock()
        start = self._clock()
        champion_pctr = _validate_scores(champion_scorer(features), len(bid), CHAMPION)
        champion_ms = (self._clock() - start) * 1000
        candidate_pctr = None
        candidate_ms = None
        if score_candidate:
            start = self._clock()
            candidate_pctr = _validate_scores(candidate_scorer(features), len(bid), CANDIDATE)
            candidate_ms = (self._clock() - start) * 1000

        served_pctr = candidate_pctr if served_by == CANDIDATE else champion_pctr
        winners, prices = run_auction(served_pctr, bid, n_slots)
        return RankOutcome(
            served_by=served_by,
            shadow_scored=bool(score_candidate and served_by == CHAMPION),
            winners=winners,
            prices=prices,
            served_pctr=served_pctr,
            disagreement=(
                disagreement(champion_pctr, candidate_pctr, bid, n_slots) if candidate_pctr is not None else None
            ),
            champion_latency_ms=champion_ms,
            candidate_latency_ms=candidate_ms,
            total_latency_ms=(self._clock() - total_start) * 1000,
        )

    def check_canary_health(self, clicks, candidate_pctr) -> dict:
        """Roll back automatically when canary calibration alerts.

        Uses the drift module's calibration ratio / ECE alert bands on
        observed canary outcomes. Below min_health_samples the check
        reports "insufficient_data" and changes nothing: a handful of
        impressions cannot distinguish a miscalibrated candidate from
        noise, and rolling back on noise would make every canary flap.
        Warn does not roll back; only alert does.
        """
        summary = calibration_summary(clicks, candidate_pctr, self.thresholds)
        if summary["n"] < self.min_health_samples:
            return {**summary, "action": "insufficient_data", "mode": self.mode}
        if summary["status"] == "alert" and not self.rolled_back:
            self.rollback(
                "canary calibration alert: "
                f"ratio={summary['calibration_ratio']}, ece={summary['ece']:.4f} "
                f"over {summary['n']} impressions"
            )
            return {**summary, "action": "rolled_back", "mode": self.mode}
        return {**summary, "action": "none", "mode": self.mode}
