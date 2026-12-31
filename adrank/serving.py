"""Online ranking service.

POST /rank takes a user and a list of candidate ads, looks up features in the online
feature store, scores every candidate with the ONNX click model, runs the auction,
and returns the winning ads with their predicted CTR and price. Each user is assigned
to an experiment arm by hashing their id, so the same user always sees the same arm.

Model selection comes from the local registry (adrank/registry.py) when one is
configured, by argument or by the ADRANK_REGISTRY environment variable: serving
loads the champion pointer's artifact (checksum-verified), and the candidate
pointer, when set, is what shadow scoring and canary routing use through
adrank/deployment.py. The deployment state persisted in the registry (mode,
canary share, rollback reason) is restored on startup, so a rollback survives a
restart instead of quietly resurrecting the candidate. Without a registry the
service keeps the legacy behaviour: artifacts/server_model.onnx, no version,
no shadow or canary, reported as model_version "unregistered".

Deployment interacts with the A/B experiment in one stated way: the control arm
always ranks by historical ad CTR and is never shadow-scored or canaried, so a
candidate model can only reach treatment users. Canary membership is still the
version-salted hash from adrank/deployment.py, independent of the experiment
salt, but the effective canary population is the routed share of treatment
users, not of all users. That keeps the control arm a clean control while a
candidate rolls out; the cost is that canary exposure accrues at roughly half
the rate the share alone suggests, which the bench reports explicitly.

Run with:  uvicorn adrank.serving:app
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from adrank.assignment import assign_arm
from adrank.auction import run_auction
from adrank.deployment import DeploymentController
from adrank.feature_store import FeatureStore
from adrank.features import FEATURE_COLUMNS
from adrank.onnx_export import OnnxClickModel
from adrank.registry import ModelRegistry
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
    # Which model actually served, and the deployment state it served under.
    # Control serves no model: served_by "control", model_version None.
    served_by: str = "champion"
    model_version: str | None = None
    deployment_mode: str = "champion_only"
    shadow_scored: bool = False
    disagreement: dict | None = None


class Ranker:
    """Champion model, optional candidate, and the controller routing between them.

    State changes (enable_shadow, start_canary, rollback, the canary health
    check, reload_from_registry) take the same lock as rank(), so a request
    never observes a half-swapped champion/candidate pair in this process.
    That is single-process consistency only; two serving processes sharing one
    registry directory would each hold their own controller until reloaded,
    which is a stated limit of the local registry, not a hidden one.
    """

    def __init__(
        self,
        store: FeatureStore,
        model: OnnxClickModel,
        *,
        candidate_model: OnnxClickModel | None = None,
        champion_version: str = "unregistered",
        candidate_version: str | None = None,
        controller: DeploymentController | None = None,
        registry: ModelRegistry | None = None,
    ):
        self.store = store
        self.model = model
        self.candidate_model = candidate_model
        self.champion_version = champion_version
        self.candidate_version = candidate_version
        self.controller = controller
        self.registry = registry
        self._lock = threading.Lock()
        if (candidate_model is None) != (candidate_version is None):
            raise ValueError("candidate_model and candidate_version must be set together")
        if controller is not None and candidate_model is None:
            raise ValueError("a deployment controller needs a candidate model")

    @property
    def deployment_mode(self) -> str:
        return self.controller.mode if self.controller is not None else "champion_only"

    def deployment_state(self) -> dict:
        return {
            "champion_version": self.champion_version,
            "candidate_version": self.candidate_version,
            "mode": self.deployment_mode,
            "canary_share": self.controller.canary_share if self.controller else 0.0,
            "rollback_reason": self.controller.rollback_reason if self.controller else None,
            "registry": str(self.registry.root) if self.registry else None,
        }

    def features(self, req: RankRequest) -> np.ndarray:
        cands = [(c.ad_id, c.advertiser_id, c.category, c.bid) for c in req.candidates]
        return self.store.online_features(req.user_id, req.hour, req.device, cands)

    def score(self, req: RankRequest, arm: str) -> np.ndarray:
        # Every ad is scored as if it were in the top slot, then the auction places it.
        X = self.features(req)
        if arm == "control":
            return X[:, FEATURE_COLUMNS.index("ad_ctr_7d")]  # control: historical ad CTR only
        return self.model.predict(X)

    # -- operator state changes, persisted to the registry when attached --

    def _require_controller(self) -> DeploymentController:
        if self.controller is None:
            raise ValueError("no candidate model is configured, so there is nothing to deploy")
        return self.controller

    def _persist_deployment(self) -> None:
        if self.registry is not None and self.controller is not None:
            self.registry.set_deployment(
                self.controller.mode,
                self.controller.canary_share,
                self.controller.rollback_reason,
            )

    def enable_shadow(self) -> dict:
        with self._lock:
            self._require_controller().enable_shadow()
            self._persist_deployment()
            return self.deployment_state()

    def start_canary(self, share: float) -> dict:
        with self._lock:
            self._require_controller().start_canary(share)
            self._persist_deployment()
            return self.deployment_state()

    def champion_only(self) -> dict:
        with self._lock:
            self._require_controller().reset_to_champion_only()
            self._persist_deployment()
            return self.deployment_state()

    def rollback(self, reason: str) -> dict:
        """Everyone back to the champion, shadow off, persisted across restarts."""
        with self._lock:
            self._require_controller().rollback(reason)
            self._persist_deployment()
            return self.deployment_state()

    def check_canary_health(self, clicks, candidate_pctr) -> dict:
        """Automatic rollback on a calibration alert; a rollback is persisted."""
        with self._lock:
            result = self._require_controller().check_canary_health(clicks, candidate_pctr)
            if result["action"] == "rolled_back":
                self._persist_deployment()
            return result

    def reload_from_registry(self) -> dict:
        """Re-resolve champion/candidate pointers and deployment state.

        This is how a promotion takes effect without a restart: promote in the
        registry, then reload. Artifacts are checksum-verified on resolve.
        """
        if self.registry is None:
            raise ValueError("this ranker is not attached to a registry")
        champion, candidate, controller = _load_from_registry(self.registry)
        with self._lock:
            self.model, self.champion_version = champion
            self.candidate_model, self.candidate_version = candidate if candidate else (None, None)
            self.controller = controller
            return self.deployment_state()

    def rank(self, req: RankRequest) -> RankResponse:
        start = time.perf_counter()
        arm = assign_arm(req.user_id)
        bid = np.array([c.bid for c in req.candidates])
        n_slots = min(N_SLOTS, len(bid))
        with self._lock:
            if arm == "control":
                # Control is never shadow-scored or canaried; see module docstring.
                pctr = self.score(req, arm)
                winners, prices = run_auction(pctr, bid, n_slots)
                served_by, model_version = "control", None
                shadow_scored, disagreement = False, None
            elif self.controller is not None:
                outcome = self.controller.rank(
                    req.user_id,
                    self.features(req),
                    bid,
                    n_slots,
                    champion_scorer=self.model.predict,
                    candidate_scorer=self.candidate_model.predict,
                )
                pctr, winners, prices = outcome.served_pctr, outcome.winners, outcome.prices
                served_by = outcome.served_by
                model_version = (
                    self.candidate_version if served_by == "candidate" else self.champion_version
                )
                shadow_scored, disagreement = outcome.shadow_scored, outcome.disagreement
            else:
                pctr = self.model.predict(self.features(req))
                winners, prices = run_auction(pctr, bid, n_slots)
                served_by, model_version = "champion", self.champion_version
                shadow_scored, disagreement = False, None
            mode = self.deployment_mode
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
        return RankResponse(
            arm=arm,
            placements=placements,
            latency_ms=(time.perf_counter() - start) * 1000,
            served_by=served_by,
            model_version=model_version,
            deployment_mode=mode,
            shadow_scored=shadow_scored,
            disagreement=disagreement,
        )


def _load_from_registry(registry: ModelRegistry):
    """Champion (and candidate + controller, when a candidate pointer is set)."""
    champion_record, champion_path = registry.resolve("champion")
    champion = (OnnxClickModel(champion_path), champion_record.version)
    pointers = registry.pointers()
    if not pointers["candidate"]:
        if pointers["deployment"]["mode"] in ("shadow", "canary"):
            raise ValueError("registry deployment mode needs a candidate, but none is set")
        return champion, None, None
    candidate_record, candidate_path = registry.resolve("candidate")
    controller = DeploymentController(
        candidate_version=candidate_record.version,
        champion_version=champion_record.version,
    )
    state = pointers["deployment"]
    if state["mode"] == "shadow":
        controller.enable_shadow()
    elif state["mode"] == "canary":
        controller.start_canary(state["canary_share"])
    elif state["mode"] == "rolled_back":
        controller.rollback(state["rollback_reason"] or "rolled back")
    candidate = (OnnxClickModel(candidate_path), candidate_record.version)
    return champion, candidate, controller


def create_app(
    artifacts: Path | None = None,
    registry: ModelRegistry | Path | str | None = None,
    deployment_mode: str | None = None,
    canary_share: float | None = None,
) -> FastAPI:
    """Build the app. With a registry, models come from its pointers; the
    artifacts directory then only supplies the feature store. Explicit
    deployment_mode/canary_share override the persisted registry state and are
    written back to it, so what serving runs is what the registry records."""
    artifacts = artifacts or Path(os.environ.get("ADRANK_ARTIFACTS", "artifacts"))
    if registry is None and os.environ.get("ADRANK_REGISTRY"):
        registry = ModelRegistry(os.environ["ADRANK_REGISTRY"])
    elif registry is not None and not isinstance(registry, ModelRegistry):
        registry = ModelRegistry(registry)

    store = FeatureStore.load(artifacts / "feature_store")
    if registry is not None:
        champion, candidate, controller = _load_from_registry(registry)
        ranker = Ranker(
            store,
            champion[0],
            candidate_model=candidate[0] if candidate else None,
            champion_version=champion[1],
            candidate_version=candidate[1] if candidate else None,
            controller=controller,
            registry=registry,
        )
        if deployment_mode is not None:
            if deployment_mode == "shadow":
                ranker.enable_shadow()
            elif deployment_mode == "canary":
                if canary_share is None:
                    raise ValueError("canary mode needs canary_share")
                ranker.start_canary(canary_share)
            elif deployment_mode == "rolled_back":
                ranker.rollback("rolled back at startup")
            elif deployment_mode == "champion_only":
                if controller is not None:
                    ranker.champion_only()
            else:
                raise ValueError(f"unknown deployment_mode {deployment_mode!r}")
    else:
        if deployment_mode is not None or canary_share is not None:
            raise ValueError("deployment_mode/canary_share need a registry with a candidate")
        ranker = Ranker(store, OnnxClickModel(artifacts / "server_model.onnx"))

    api = FastAPI(title="Ad ranking service")
    api.state.ranker = ranker

    @api.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @api.get("/deployment")
    def deployment() -> dict:
        return ranker.deployment_state()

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
