import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from adrank import quantization
from adrank.features import FEATURE_COLUMNS


def _export(feature_frame, tmp_path):
    X = feature_frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y = feature_frame["click"].to_numpy()
    model = HistGradientBoostingClassifier(max_iter=30, max_depth=3, random_state=0)
    model.fit(X, y)
    path = tmp_path / "model.onnx"
    path.write_bytes(to_onnx(model, X[:1], options={"zipmap": False}, target_opset=17).SerializeToString())
    return path, X, y


def _predict(path, X):
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session.run(None, {session.get_inputs()[0].name: X})[1][:, 1]


def test_tree_ensemble_has_no_dynamically_quantizable_ops(feature_frame, tmp_path):
    path, _, _ = _export(feature_frame, tmp_path)
    info = quantization.inspect_graph(path)
    assert info["ops"] == {"TreeEnsembleClassifier": 1}
    assert info["quantizable_ops"] == []
    assert info["float_attributes"]["nodes_values"] > 0
    result = quantization.try_dynamic_int8(path, tmp_path / "dynamic.onnx")
    assert result["status"] == "failed"


def test_int8_grid_keeps_auc_and_predictions_close(feature_frame, tmp_path):
    path, X, y = _export(feature_frame, tmp_path)
    quantized = tmp_path / "int8_grid.onnx"
    meta = quantization.int8_grid_quantize(path, quantized)
    base, grid = _predict(path, X), _predict(quantized, X)
    assert abs(roc_auc_score(y, base) - roc_auc_score(y, grid)) < 0.01
    assert np.mean(np.abs(base - grid)) < 0.01
    # Int8 storage of the quantized attributes would be about a quarter of fp32.
    assert meta["packed_int8_bytes_estimate"] < meta["fp32_attribute_bytes"] / 2
    # The dequantized graph is the same size, attributes are still floats.
    assert meta["size_bytes"] == path.stat().st_size


def test_drop_hitrates_changes_no_prediction(feature_frame, tmp_path):
    path, X, _ = _export(feature_frame, tmp_path)
    stripped = tmp_path / "no_hitrates.onnx"
    meta = quantization.drop_hitrates(path, stripped)
    assert meta["hitrates_removed"] > 0
    assert meta["size_bytes"] < path.stat().st_size
    assert np.abs(_predict(path, X) - _predict(stripped, X)).max() == 0.0
