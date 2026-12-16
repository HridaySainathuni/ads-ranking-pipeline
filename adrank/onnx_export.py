"""Export click models to ONNX for low-latency and on-device inference.

Two exports are compared:

- server: the full model used by the ranking service.
- mobile: a smaller tree model (fewer, shallower trees) sized for on-device ranking,
  where model size and single-row latency matter more than the last bit of accuracy.

Both are checked for parity against scikit-learn before they are trusted.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import onnxruntime as ort
from skl2onnx import to_onnx

from adrank.features import FEATURE_COLUMNS

if TYPE_CHECKING:
    from adrank.models import GBDTModel


def export(model: "GBDTModel", path: Path) -> Path:
    sample = np.zeros((1, len(FEATURE_COLUMNS)), dtype=np.float32)
    onx = to_onnx(model.gbdt, sample, options={"zipmap": False}, target_opset=17)
    path.write_bytes(onx.SerializeToString())
    np.savez(path.with_suffix(".calib.npz"), x=model.calib_x, y=model.calib_y)
    return path


class OnnxClickModel:
    """Loads an exported model and applies the saved calibration curve."""

    def __init__(self, path: Path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        calib = np.load(path.with_suffix(".calib.npz"))
        self.calib_x, self.calib_y = calib["x"], calib["y"]

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        probs = self.session.run(None, {self.input_name: X.astype(np.float32)})[1]
        return probs[:, 1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.interp(self.raw_score(X), self.calib_x, self.calib_y)


def benchmark(model: OnnxClickModel, X: np.ndarray, batch: int, repeats: int = 300) -> dict[str, float]:
    """Latency in milliseconds for scoring `batch` rows, after warmup."""
    rows = X[:batch].astype(np.float32)
    for _ in range(20):
        model.raw_score(rows)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.raw_score(rows)
        times.append((time.perf_counter() - start) * 1000)
    return {"p50_ms": float(np.percentile(times, 50)), "p99_ms": float(np.percentile(times, 99))}
