import pytest
from fastapi.testclient import TestClient

from adrank import models, onnx_export, serving


@pytest.fixture
def client(feature_frame, store_dir):
    model = models.train_gbdt(feature_frame.iloc[:3000], feature_frame.iloc[3000:], n_trees=20, max_depth=3)
    onnx_export.export(model, store_dir.parent / "server_model.onnx")
    return TestClient(serving.create_app(store_dir.parent))


def request(n=5, device="ios"):
    return {
        "user_id": 1,
        "hour": 20,
        "device": device,
        "candidates": [{"ad_id": 10 + i, "advertiser_id": 1, "category": i % 3, "bid": 1.0 + i / 10} for i in range(n)],
    }


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_rank_returns_up_to_three_slots_in_ecpm_order(client):
    body = client.post("/rank", json=request()).json()
    assert body["arm"] in {"control", "treatment"}
    ecpm = [p["ecpm"] for p in body["placements"]]
    assert len(ecpm) == 3 and ecpm == sorted(ecpm, reverse=True)
    assert all(p["cost_per_click"] <= 1.5 for p in body["placements"])


def test_unknown_entities_fall_back_to_priors(client):
    body = client.post("/rank", json={**request(), "user_id": 999}).json()
    assert len(body["placements"]) == 3


def test_invalid_device_is_rejected(client):
    assert client.post("/rank", json=request(device="windows")).status_code == 422
