"""Int8 quantization for the exported click models, and why dynamic quantization does not apply.

The server and mobile models export to a single ai.onnx.ml TreeEnsembleClassifier
node. There are no MatMul or Gemm weights for ONNX Runtime dynamic quantization
to shrink: split thresholds and leaf weights live in float attributes
(nodes_values, class_weights), and onnxruntime.quantization.quantize_dynamic
fails on this graph. `try_dynamic_int8` records that outcome instead of hiding it.

What int8 can mean for a tree ensemble is an int8 grid over those attributes:
branch thresholds quantized per feature (asymmetric, 255 levels between the
feature's min and max threshold) and leaf weights quantized symmetrically
(127 levels each side of zero), then dequantized back into float attributes so
the graph still runs in ONNX Runtime. That measures the accuracy cost of int8
storage. It does not shrink the .onnx file, because the attributes are still
floats in the protobuf, and it does not change inference latency. The packed
size estimate in the returned metadata is what a custom int8 sidecar format
would save on the float attributes alone.

nodes_hitrates is carried in the export but does not affect scoring, which
`drop_hitrates` verifies by construction in the tests: removing it changes no
prediction and is a larger, free size saving than int8 packing the weights.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx

# Ops ONNX Runtime dynamic quantization knows how to quantize weights for.
DYNAMIC_QUANTIZABLE_OPS = {"MatMul", "Gemm", "Conv", "ConvTranspose", "LSTM", "GRU", "RNN", "EmbedLayerNormalization"}


def inspect_graph(path: Path) -> dict:
    """Op inventory and float-attribute sizes for an exported model."""
    model = onnx.load(str(path))
    ops: dict[str, int] = {}
    float_attributes: dict[str, int] = {}
    for node in model.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.FLOATS and len(attr.floats) > 1:
                float_attributes[attr.name] = float_attributes.get(attr.name, 0) + len(attr.floats)
    return {
        "ops": ops,
        "quantizable_ops": sorted(op for op in ops if op in DYNAMIC_QUANTIZABLE_OPS),
        "float_attributes": float_attributes,
        "size_bytes": path.stat().st_size,
    }


def try_dynamic_int8(src: Path, dst: Path) -> dict:
    """Attempt ONNX Runtime dynamic int8 quantization and report what happens.

    Returns a status dict rather than raising, because "this graph has nothing
    dynamic quantization can shrink" is a result worth recording in the report.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    info = inspect_graph(src)
    result = {"quantizable_ops": info["quantizable_ops"], "ops": info["ops"]}
    try:
        quantize_dynamic(str(src), str(dst), weight_type=QuantType.QInt8)
    except Exception as exc:  # noqa: BLE001 - the failure itself is the measurement
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        return result
    result.update(status="ok", size_bytes=dst.stat().st_size)
    return result


def _tree_node(model: onnx.ModelProto):
    for node in model.graph.node:
        if node.op_type in ("TreeEnsembleClassifier", "TreeEnsembleRegressor", "TreeEnsemble"):
            return node
    raise ValueError("no TreeEnsemble node in graph")


def _symmetric_int8(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Round values onto a symmetric int8 grid and dequantize back to float."""
    peak = float(np.max(np.abs(values))) if len(values) else 0.0
    scale = peak / 127.0 if peak > 0 else 1.0
    codes = np.clip(np.round(values / scale), -127, 127)
    return (codes * scale).astype(np.float32), scale


def int8_grid_quantize(src: Path, dst: Path) -> dict:
    """Quantize tree thresholds and leaf weights onto int8 grids, dequantized in place.

    Branch thresholds get one asymmetric grid per feature, because threshold
    ranges differ by feature (a CTR threshold near 0.03 and a log-bid threshold
    near 1.0 should not share a scale). Leaf weights share one symmetric grid.
    Returns metadata including the packed byte estimate for int8 storage of the
    quantized attributes (one byte per code plus one float scale per grid).
    """
    model = onnx.load(str(src))
    node = _tree_node(model)
    attrs = {a.name: a for a in node.attribute}

    values = np.asarray(attrs["nodes_values"].floats, dtype=np.float64)
    feature_ids = np.asarray(attrs["nodes_featureids"].ints)
    modes = [m.decode() if isinstance(m, bytes) else m for m in attrs["nodes_modes"].strings]
    branch = np.array([m != "LEAF" for m in modes])

    quantized = values.copy()
    threshold_scales: dict[int, float] = {}
    n_threshold_codes = 0
    for feature in np.unique(feature_ids[branch]):
        idx = np.where(branch & (feature_ids == feature))[0]
        lo, hi = float(values[idx].min()), float(values[idx].max())
        scale = (hi - lo) / 255.0 if hi > lo else 1.0
        codes = np.clip(np.round((values[idx] - lo) / scale), 0, 255)
        quantized[idx] = lo + codes * scale
        threshold_scales[int(feature)] = scale
        n_threshold_codes += len(idx)
    del attrs["nodes_values"].floats[:]
    attrs["nodes_values"].floats.extend(quantized.astype(np.float32).tolist())

    weights = np.asarray(attrs["class_weights"].floats, dtype=np.float64)
    dequantized_weights, weight_scale = _symmetric_int8(weights)
    del attrs["class_weights"].floats[:]
    attrs["class_weights"].floats.extend(dequantized_weights.tolist())

    onnx.save(model, str(dst))
    packed_bytes = n_threshold_codes + len(weights) + 4 * (len(threshold_scales) + 1)
    fp32_bytes = 4 * (n_threshold_codes + len(weights))
    return {
        "branch_thresholds_quantized": int(n_threshold_codes),
        "leaf_weights_quantized": int(len(weights)),
        "threshold_grids": len(threshold_scales),
        "leaf_weight_scale": weight_scale,
        "packed_int8_bytes_estimate": int(packed_bytes),
        "fp32_attribute_bytes": int(fp32_bytes),
        "size_bytes": dst.stat().st_size,
    }


def drop_hitrates(src: Path, dst: Path) -> dict:
    """Remove nodes_hitrates, which the export carries but scoring does not use."""
    model = onnx.load(str(src))
    node = _tree_node(model)
    removed = 0
    for attr in node.attribute:
        if attr.name == "nodes_hitrates":
            removed = len(attr.floats)
            del attr.floats[:]
    onnx.save(model, str(dst))
    return {"hitrates_removed": int(removed), "size_bytes": dst.stat().st_size}
