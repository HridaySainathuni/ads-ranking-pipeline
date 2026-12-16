"""Online ranking service.

POST /rank takes a user and a list of candidate ads, looks up features in the online
feature store, scores every candidate with the ONNX click model, runs the auction,
and returns the winning ads with their predicted CTR and price. Each user is assigned
to an experiment arm by hashing their id, so the same user always sees the same arm.

Run with:  uvicorn adrank.serving:app
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from adrank.assignment import assign_arm
from adrank.auction import run_auction
from adrank.feature_store import FeatureStore
from adrank.features import FEATURE_COLUMNS
from adrank.onnx_export import OnnxClickModel
from adrank.world import N_SLOTS


class Candidate(BaseModel):
    ad_id: int
    advertiser_id: int
    category: int
    bid: float = Field(gt=0)


class RankRequest(BaseModel):
    user_id: int
    hour: int = Field(ge=0, le=23)
    device: str = Field(pattern="^(ios|android)$")
    candidates: list[Candidate] = Field(min_length=1, max_length=500)


class Placement(BaseModel):
    slot: int
    ad_id: int
    pctr: float
    ecpm: float
    cost_per_click: float


class RankResponse(BaseModel):
    arm: str
    placements: list[Placement]
    latency_ms: float


class Ranker:
    def __init__(self, store: FeatureStore, model: OnnxClickModel):
        self.store = store
        self.model = model

    def score(self, req: RankRequest, arm: str) -> np.ndarray:
        # Every ad is scored as if it were in the top slot, then the auction places it.
        cands = [(c.ad_id, c.advertiser_id, c.category, c.bid) for c in req.candidates]
        X = self.store.online_features(req.user_id, req.hour, req.device, cands)
        if arm == "control":
            return X[:, FEATURE_COLUMNS.index("ad_ctr_7d")]  # control: historical ad CTR only
        return self.model.predict(X)

    def rank(self, req: RankRequest) -> RankResponse:
        start = time.perf_counter()
        arm = assign_arm(req.user_id)
        pctr = self.score(req, arm)
        bid = np.array([c.bid for c in req.candidates])
        winners, prices = run_auction(pctr, bid, min(N_SLOTS, len(bid)))
        placements = [
            Placement(
                slot=i,
                ad_id=req.candidates[w].ad_id,
                pctr=float(pctr[w]),
                ecpm=float(pctr[w] * bid[w] * 1000),
                cost_per_click=float(prices[i]),
            )
            for i, w in enumerate(winners)
        ]
        return RankResponse(arm=arm, placements=placements, latency_ms=(time.perf_counter() - start) * 1000)


def create_app(artifacts: Path | None = None) -> FastAPI:
    artifacts = artifacts or Path(os.environ.get("ADRANK_ARTIFACTS", "artifacts"))
    ranker = Ranker(FeatureStore.load(artifacts / "feature_store"), OnnxClickModel(artifacts / "server_model.onnx"))
    api = FastAPI(title="Ad ranking service")

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.post("/rank", response_model=RankResponse)
    def rank(req: RankRequest) -> RankResponse:
        try:
            return ranker.rank(req)
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err

    return api


def __getattr__(name: str):
    # Lets `uvicorn adrank.serving:app` build the app lazily, so importing this module
    # in tests does not require trained artifacts on disk.
    if name == "app":
        return create_app()
    raise AttributeError(name)
