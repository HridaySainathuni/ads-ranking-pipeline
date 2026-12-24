"""ONNX int8 quantization: dynamic attempt, int8 grid parity, size and latency.

Trains the server (200 trees, depth 6) and mobile (40 trees, depth 4) gradient
boosted models on a simulated feature table with the same 15 feature columns
and roughly the same marginals as the pipeline features, exports both to ONNX
the same way scripts/run_pipeline.py does, then measures:

- ONNX Runtime dynamic int8 quantization (quantize_dynamic, QInt8). Expected
  to fail: a TreeEnsemble graph has no MatMul/Gemm weights to quantize.
- An int8 grid over branch thresholds (per feature) and leaf weights
  (symmetric), dequantized back into float attributes so the graph still
  runs. AUC parity, prediction differences, packed-size estimate, latency.
- Dropping nodes_hitrates, which scoring does not use, and gzip size, as the
  honest size baselines int8 has to beat.

Usage: python bench/onnx_quantization.py
Writes reports/onnx_quantization.json. All data is simulated; absolute AUC is
from the simulated feature table, the parity deltas are the result.
"""
from __future__ import annotations

import gzip
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adrank import quantization
from adrank.features import FEATURE_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
SEED = 7
N_TRAIN = 160_000
N_TEST = 40_000


def simulate_features(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Feature table with pipeline-like marginals and a known click logit."""
    ctr = lambda a, b: rng.beta(a, b, n)  # noqa: E731
    user_ctr, ad_ctr, adv_ctr, user_cat_ctr = ctr(2, 40), ctr(2, 40), ctr(2, 40), ctr(2, 40)
    log_imps = [np.clip(rng.normal(m, 1.0, n), 0, None) for m in (2.0, 3.0, 3.5, 1.0)]
    view_share = rng.beta(2, 5, n)
    log_views = np.clip(rng.normal(3.0, 1.0, n), 0, None)
    log_bid = rng.normal(0.0, 0.5, n)
    slot = rng.integers(0, 3, n).astype(float)
    is_android = rng.integers(0, 2, n).astype(float)
    angle = rng.uniform(0, 2 * np.pi, n)
    X = np.column_stack([
        user_ctr, ad_ctr, adv_ctr, user_cat_ctr, *log_imps,
        view_share, log_views, log_bid, slot, is_android, np.sin(angle), np.cos(angle),
    ]).astype(np.float32)
    assert X.shape[1] == len(FEATURE_COLUMNS)
    logit = (-4.4 + 14 * ad_ctr + 10 * user_cat_ctr + 2.2 * view_share
             + 0.4 * log_bid - 0.55 * slot - 0.25 * is_android * slot)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


def _session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def _predict(session: ort.InferenceSession, X: np.ndarray) -> np.ndarray:
    return session.run(None, {session.get_inputs()[0].name: X})[1][:, 1]


def _latency(session: ort.InferenceSession, X: np.ndarray, batch: int, repeats: int = 300) -> dict:
    rows = X[:batch]
    for _ in range(20):
        _predict(session, rows)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        _predict(session, rows)
        times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p99_ms": float(np.percentile(times, 99))}


def _variant(path: Path, X: np.ndarray, y: np.ndarray, base_pred: np.ndarray) -> dict:
    session = _session(path)
    pred = _predict(session, X)
    return {
        "size_bytes": path.stat().st_size,
        "auc": float(roc_auc_score(y, pred)),
        "max_abs_diff_vs_fp32": float(np.max(np.abs(pred - base_pred))),
        "mean_abs_diff_vs_fp32": float(np.mean(np.abs(pred - base_pred))),
        "latency_1_row": _latency(session, X, batch=1),
        "latency_20_rows": _latency(session, X, batch=20),
    }


def build_report() -> dict:
    rng = np.random.default_rng(SEED)
    X_train, y_train = simulate_features(N_TRAIN, rng)
    X_test, y_test = simulate_features(N_TEST, rng)
    report = {
        "note": "simulated feature table, same 15 columns and server/mobile tree shapes as the pipeline; "
                "absolute AUC is from this table, parity deltas are the result",
        "seed": SEED,
        "train_rows": N_TRAIN,
        "test_rows": N_TEST,
        "test_ctr": float(y_test.mean()),
        "models": {},
    }
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, trees, depth in (("server", 200, 6), ("mobile", 40, 4)):
            model = HistGradientBoostingClassifier(
                max_iter=trees, max_depth=depth, learning_rate=0.05, min_samples_leaf=200,
                l2_regularization=1.0, early_stopping=False, random_state=0,
            ).fit(X_train, y_train)
            fp32 = tmp / f"{name}.onnx"
            fp32.write_bytes(
                to_onnx(model, X_train[:1], options={"zipmap": False}, target_opset=17).SerializeToString()
            )
            base_pred = _predict(_session(fp32), X_test)

            dynamic = quantization.try_dynamic_int8(fp32, tmp / f"{name}.dynamic_int8.onnx")
            grid_path = tmp / f"{name}.int8_grid.onnx"
            grid_meta = quantization.int8_grid_quantize(fp32, grid_path)
            no_hit_path = tmp / f"{name}.no_hitrates.onnx"
            no_hit_meta = quantization.drop_hitrates(fp32, no_hit_path)

            report["models"][name] = {
                "trees": trees,
                "max_depth": depth,
                "graph": quantization.inspect_graph(fp32),
                "dynamic_int8": dynamic,
                "fp32": _variant(fp32, X_test, y_test, base_pred),
                "int8_grid": {**_variant(grid_path, X_test, y_test, base_pred), **grid_meta},
                "fp32_no_hitrates": {**_variant(no_hit_path, X_test, y_test, base_pred), **no_hit_meta},
                "gzip_fp32_bytes": len(gzip.compress(fp32.read_bytes(), compresslevel=9)),
            }
    return report


def main() -> dict:
    report = build_report()
    for name, m in report["models"].items():
        print(name, "dynamic int8:", m["dynamic_int8"]["status"],
              m["dynamic_int8"].get("error", ""))
        for variant in ("fp32", "int8_grid", "fp32_no_hitrates"):
            v = m[variant]
            print(f"  {variant}: {v['size_bytes']} bytes, AUC {v['auc']:.6f}, "
                  f"max diff {v['max_abs_diff_vs_fp32']:.2e}, mean diff {v['mean_abs_diff_vs_fp32']:.2e}, "
                  f"20-row p50 {v['latency_20_rows']['p50_ms'] * 1000:.0f} us")
        print(f"  gzip fp32: {m['gzip_fp32_bytes']} bytes, "
              f"packed int8 attribute estimate: {m['int8_grid']['packed_int8_bytes_estimate']} bytes "
              f"vs fp32 attributes {m['int8_grid']['fp32_attribute_bytes']} bytes")
    (ROOT / "reports" / "onnx_quantization.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
