"""Experiment assignment."""
from __future__ import annotations

import hashlib

EXPERIMENT = "ranker_v2"


def assign_arm(user_id: int, experiment: str = EXPERIMENT, treatment_share: float = 0.5) -> str:
    """Deterministic split by hashing the user id.

    The same user always lands in the same arm. Salting with the experiment name keeps
    assignments independent across experiments.
    """
    digest = hashlib.sha256(f"{experiment}:{user_id}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return "treatment" if bucket < treatment_share else "control"
