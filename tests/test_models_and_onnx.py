import numpy as np

from adrank import models, onnx_export
from adrank.features import FEATURE_COLUMNS


def test_gbdt_learns_signal(feature_frame):
    train, calib = feature_frame.iloc[:3000], feature_frame.iloc[3000:]
    model = models.train_gbdt(train, calib, n_trees=30, max_depth=3)
    p = model.predict(feature_frame)
    hi = p[feature_frame["user_cat_view_share_7d"] > 0.8].mean()
    lo = p[feature_frame["user_cat_view_share_7d"] < 0.2].mean()
    assert hi > lo
    assert np.all((p >= 0) & (p <= 1))


def test_onnx_export_matches_sklearn(feature_frame, tmp_path):
    train, calib = feature_frame.iloc[:3000], feature_frame.iloc[3000:]
    model = models.train_gbdt(train, calib, n_trees=30, max_depth=3)
    path = onnx_export.export(model, tmp_path / "model.onnx")
    served = onnx_export.OnnxClickModel(path)
    X = feature_frame[FEATURE_COLUMNS].to_numpy()
    assert np.abs(served.raw_score(X) - model.raw_score(feature_frame)).max() < 1e-5
    assert np.abs(served.predict(X) - model.predict(feature_frame)).max() < 1e-3
