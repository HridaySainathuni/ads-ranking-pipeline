import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from adrank import models, onnx_export, serving
from adrank.assignment import assign_arm
from adrank.deployment import DeploymentController, in_canary
from adrank.feature_store import FeatureStore
from adrank.registry import ModelRegistry

META = dict(
    git_sha="abc1234",
    training_data_window="days 7-11 train, day 12 calibrate, day 13 test",
    auc=0.806,
    normalized_entropy=0.847,
    calibration_ratio=1.02,
    onnx_parity_diff=6e-4,
)


def write_artifact(path, payload=b"fake-onnx-bytes"):
    path.write_bytes(payload)
    np.savez(path.with_suffix(".calib.npz"), x=np.array([0.0, 0.5, 1.0]), y=np.array([0.0, 0.2, 0.9]))
    return path


@pytest.fixture
def registry(tmp_path):
    reg = ModelRegistry(tmp_path / "registry")
    reg.register("gbdt-v1", write_artifact(tmp_path / "v1.onnx", b"v1-bytes"), **META)
    reg.register("gbdt-v2", write_artifact(tmp_path / "v2.onnx", b"v2-bytes-longer"), **{**META, "auc": 0.81})
    reg.set_champion("gbdt-v1")
    reg.set_candidate("gbdt-v2")
    return reg


def test_register_round_trip_and_metadata(registry):
    assert registry.list_versions() == ["gbdt-v1", "gbdt-v2"]
    record = registry.get("gbdt-v2")
    assert record.auc == 0.81 and record.git_sha == "abc1234"
    assert record.training_data_window.startswith("days 7-11")
    # Calibration curve is read from the sidecar when not passed explicitly.
    assert record.calibration_curve == {"x": [0.0, 0.5, 1.0], "y": [0.0, 0.2, 0.9]}
    assert record.artifact_size_bytes == len(b"v2-bytes-longer")
    assert record.registered_at  # timestamp recorded
    # Metadata on disk is plain JSON with the same values.
    on_disk = json.loads((registry.versions_dir / "gbdt-v2" / "metadata.json").read_text())
    assert on_disk["artifact_sha256"] == record.artifact_sha256
    resolved, path = registry.resolve("champion")
    assert resolved.version == "gbdt-v1" and path.read_bytes() == b"v1-bytes"
    assert (path.parent / "model.calib.npz").is_file()


def test_versions_are_immutable_and_validated(registry, tmp_path):
    with pytest.raises(FileExistsError):
        registry.register("gbdt-v1", write_artifact(tmp_path / "again.onnx"), **META)
    for bad in ("../escape", "a/b", "", "-leading-dash", "has space"):
        with pytest.raises(ValueError):
            registry.register(bad, write_artifact(tmp_path / "x.onnx"), **META)
    with pytest.raises(ValueError):
        registry.register("gbdt-v3", write_artifact(tmp_path / "y.onnx"), **{**META, "auc": 1.5})
    with pytest.raises(ValueError):
        registry.register(
            "gbdt-v3",
            write_artifact(tmp_path / "z.onnx"),
            **META,
            calibration_curve={"x": [0.0, 1.0], "y": [0.9, 0.1]},  # decreasing y
        )
    with pytest.raises(KeyError):
        registry.get("gbdt-v9")
    with pytest.raises(ValueError):
        registry.set_candidate("gbdt-v1")  # candidate must differ from champion


def test_checksum_tampering_fails_resolution(registry):
    path = registry.artifact_path("gbdt-v1")
    path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        registry.resolve("champion")
    # Unverified access is explicit, never the default.
    assert registry.artifact_path("gbdt-v1", verify=False) == path


def test_promotion_and_rollback_pointers(registry):
    registry.set_deployment("canary", 0.05)
    pointers = registry.promote_candidate()
    assert pointers["champion"] == "gbdt-v2"
    assert pointers["previous_champion"] == "gbdt-v1"
    assert pointers["candidate"] is None
    assert pointers["deployment"]["mode"] == "champion_only"
    with pytest.raises(ValueError):
        registry.promote_candidate()  # nothing left to promote

    pointers = registry.rollback_to_previous_champion("calibration alert after promotion")
    assert pointers["champion"] == "gbdt-v1"
    assert pointers["previous_champion"] == "gbdt-v2"
    assert pointers["deployment"] == {
        "mode": "rolled_back",
        "canary_share": 0.0,
        "rollback_reason": "calibration alert after promotion",
    }
    # The bad version stays registered; only pointers moved.
    assert registry.list_versions() == ["gbdt-v1", "gbdt-v2"]


def test_deployment_state_validation_and_persistence(registry, tmp_path):
    with pytest.raises(ValueError):
        registry.set_deployment("canary", 0.0)
    with pytest.raises(ValueError):
        registry.set_deployment("shadow", 0.05)  # share only in canary mode
    with pytest.raises(ValueError):
        registry.set_deployment("everywhere")
    registry.set_deployment("shadow")
    # A fresh registry object on the same directory sees the persisted state:
    # this is what serving restores after a restart.
    assert ModelRegistry(tmp_path / "registry").deployment_state()["mode"] == "shadow"
    registry.set_candidate(None)
    assert registry.deployment_state()["mode"] == "champion_only"
    with pytest.raises(ValueError):
        registry.set_deployment("shadow")  # no candidate anymore


# -- serving wiring -------------------------------------------------------


class StubModel:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=float)

    def predict(self, X):
        return self.scores[: len(X)].copy()


CHAMPION_SCORES = [0.10, 0.20, 0.05, 0.30, 0.08]
CANDIDATE_SCORES = [0.30, 0.05, 0.20, 0.02, 0.25]


def make_ranker(store_dir, registry=None):
    controller = DeploymentController("gbdt-v2", champion_version="gbdt-v1")
    return serving.Ranker(
        FeatureStore.load(store_dir),
        StubModel(CHAMPION_SCORES),
        candidate_model=StubModel(CANDIDATE_SCORES),
        champion_version="gbdt-v1",
        candidate_version="gbdt-v2",
        controller=controller,
        registry=registry,
    )


def request(user_id, n=5):
    return serving.RankRequest(
        user_id=user_id,
        hour=20,
        device="ios",
        candidates=[
            {"ad_id": 10 + i, "advertiser_id": 1, "category": i % 3, "bid": 1.0 + i / 10} for i in range(n)
        ],
    )


def treatment_users(count=200):
    return [u for u in range(count) if assign_arm(u) == "treatment"]


def test_shadow_via_ranker_returns_champion_placements(store_dir):
    ranker = make_ranker(store_dir)
    user = treatment_users()[0]
    before = ranker.rank(request(user))
    ranker.enable_shadow()
    after = ranker.rank(request(user))
    assert after.served_by == "champion" and after.model_version == "gbdt-v1"
    assert after.shadow_scored and after.deployment_mode == "shadow"
    assert [p.ad_id for p in after.placements] == [p.ad_id for p in before.placements]
    assert [p.cost_per_click for p in after.placements] == [p.cost_per_click for p in before.placements]
    assert after.disagreement["mean_abs_pctr_diff"] == pytest.approx(
        np.mean(np.abs(np.array(CANDIDATE_SCORES) - np.array(CHAMPION_SCORES)))
    )


def test_canary_via_ranker_routes_exactly_the_hashed_treatment_users(store_dir):
    ranker = make_ranker(store_dir)
    ranker.start_canary(0.5)
    for user in range(500):
        body = ranker.rank(request(user))
        if assign_arm(user) == "control":
            # Control is never canaried, even at a 50% share.
            assert body.served_by == "control" and body.model_version is None
        elif in_canary(user, "gbdt-v2", 0.5):
            assert body.served_by == "candidate" and body.model_version == "gbdt-v2"
        else:
            assert body.served_by == "champion" and body.model_version == "gbdt-v1"
    # Exact routed count among treatment users, pinned like the controller tests.
    routed = [u for u in treatment_users(2000) if in_canary(u, "gbdt-v2", 0.5)]
    served_candidate = [u for u in treatment_users(2000) if ranker.rank(request(u)).served_by == "candidate"]
    assert served_candidate == routed


def test_health_rollback_via_ranker_persists_to_registry(store_dir, registry):
    ranker = make_ranker(store_dir, registry=registry)
    ranker.start_canary(1.0)
    assert registry.deployment_state() == {"mode": "canary", "canary_share": 1.0, "rollback_reason": None}
    rng = np.random.default_rng(0)
    clicks = (rng.random(5_000) < 0.03).astype(float)
    result = ranker.check_canary_health(clicks, np.full(5_000, 0.06))
    assert result["action"] == "rolled_back"
    assert registry.deployment_state()["mode"] == "rolled_back"
    user = treatment_users()[0]
    body = ranker.rank(request(user))
    assert body.served_by == "champion" and not body.shadow_scored
    assert body.deployment_mode == "rolled_back"


@pytest.fixture
def registered_app(feature_frame, store_dir, tmp_path):
    """Real ONNX models in a registry; note there is no server_model.onnx."""
    reg = ModelRegistry(tmp_path / "registry")
    for version, n_trees in (("gbdt-v1", 20), ("gbdt-v2", 30)):
        model = models.train_gbdt(
            feature_frame.iloc[:3000], feature_frame.iloc[3000:], n_trees=n_trees, max_depth=3
        )
        artifact = tmp_path / f"{version}.onnx"
        onnx_export.export(model, artifact)
        reg.register(version, artifact, **META)
    reg.set_champion("gbdt-v1")
    reg.set_candidate("gbdt-v2")
    return reg, store_dir.parent


def test_create_app_loads_champion_from_registry(registered_app):
    reg, artifacts = registered_app
    assert not (artifacts / "server_model.onnx").exists()
    client = TestClient(serving.create_app(artifacts, registry=reg))
    state = client.get("/deployment").json()
    assert state["champion_version"] == "gbdt-v1"
    assert state["candidate_version"] == "gbdt-v2"
    assert state["mode"] == "champion_only"
    user = treatment_users()[0]
    body = client.post(
        "/rank",
        json={
            "user_id": user,
            "hour": 20,
            "device": "ios",
            "candidates": [
                {"ad_id": 10 + i, "advertiser_id": 1, "category": i % 3, "bid": 1.0} for i in range(5)
            ],
        },
    ).json()
    assert body["served_by"] == "champion" and body["model_version"] == "gbdt-v1"
    assert len(body["placements"]) == 3


def test_create_app_restores_persisted_rollback(registered_app):
    reg, artifacts = registered_app
    reg.set_deployment("rolled_back", rollback_reason="calibration alert")
    client = TestClient(serving.create_app(artifacts, registry=reg))
    state = client.get("/deployment").json()
    assert state["mode"] == "rolled_back" and state["rollback_reason"] == "calibration alert"


def test_promotion_takes_effect_on_reload(registered_app):
    reg, artifacts = registered_app
    app = serving.create_app(artifacts, registry=reg)
    ranker = app.state.ranker
    reg.promote_candidate()
    state = ranker.reload_from_registry()
    assert state["champion_version"] == "gbdt-v2" and state["candidate_version"] is None
    body = ranker.rank(request(treatment_users()[0]))
    assert body.served_by == "champion" and body.model_version == "gbdt-v2"


def test_legacy_app_without_registry_reports_unregistered(feature_frame, store_dir):
    model = models.train_gbdt(feature_frame.iloc[:3000], feature_frame.iloc[3000:], n_trees=20, max_depth=3)
    onnx_export.export(model, store_dir.parent / "server_model.onnx")
    client = TestClient(serving.create_app(store_dir.parent))
    assert client.get("/deployment").json()["champion_version"] == "unregistered"
    with pytest.raises(ValueError):
        serving.create_app(store_dir.parent, deployment_mode="shadow")
