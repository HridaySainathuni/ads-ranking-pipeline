"""Click models.

Two models are trained on the same Spark features:

- A logistic regression in Spark ML, the baseline. It trains across Spark partitions,
  so the same code scales from a laptop to a cluster.
- A gradient-boosted tree model in scikit-learn, calibrated with isotonic regression on
  a held-out day. Trees capture interactions like affinity times slot that the linear
  model cannot.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression

from adrank.features import FEATURE_COLUMNS

if TYPE_CHECKING:
    from pyspark.ml import PipelineModel
    from pyspark.sql import DataFrame


def train_spark_lr(train: DataFrame) -> PipelineModel:
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.feature import StandardScaler, VectorAssembler

    pipeline = Pipeline(
        stages=[
            VectorAssembler(inputCols=FEATURE_COLUMNS, outputCol="raw_features"),
            StandardScaler(inputCol="raw_features", outputCol="features"),
            LogisticRegression(labelCol="click", featuresCol="features", regParam=1e-4, maxIter=50),
        ]
    )
    return pipeline.fit(train)


def predict_spark_lr(model: PipelineModel, df: DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels, predicted CTR) for df, collected together so rows stay aligned."""
    from pyspark.ml.functions import vector_to_array

    out = model.transform(df).select("click", vector_to_array("probability")[1].alias("p")).toPandas()
    return out["click"].to_numpy(), out["p"].to_numpy()


@dataclass
class GBDTModel:
    """Gradient-boosted trees plus an isotonic calibration curve.

    The calibration is kept as two arrays instead of a wrapped estimator, so the
    serving layer can apply it with one np.interp call on top of the ONNX model.
    """

    gbdt: HistGradientBoostingClassifier
    calib_x: np.ndarray
    calib_y: np.ndarray

    def raw_score(self, X: pd.DataFrame) -> np.ndarray:
        return self.gbdt.predict_proba(as_float32(X))[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return calibrate(self.raw_score(X), self.calib_x, self.calib_y)


def as_float32(df: pd.DataFrame) -> np.ndarray:
    """Model inputs are float32 everywhere, so training, sklearn and ONNX see identical values."""
    return df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)


def calibrate(raw: np.ndarray, calib_x: np.ndarray, calib_y: np.ndarray) -> np.ndarray:
    return np.interp(raw, calib_x, calib_y)


def train_gbdt(
    train: pd.DataFrame, calib: pd.DataFrame, n_trees: int = 200, max_depth: int = 6, seed: int = 0,
    *, sample_weight: np.ndarray | None = None, calibration_weight: np.ndarray | None = None,
) -> GBDTModel:
    gbdt = HistGradientBoostingClassifier(
        max_iter=n_trees,
        max_depth=max_depth,
        learning_rate=0.05,
        min_samples_leaf=200,       # clicks are rare, so leaves need many rows to be stable
        l2_regularization=1.0,
        early_stopping=False,
        random_state=seed,
    )
    gbdt.fit(as_float32(train), train["click"], sample_weight=sample_weight)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(gbdt.predict_proba(as_float32(calib))[:, 1], calib["click"], sample_weight=calibration_weight)
    return GBDTModel(gbdt, iso.X_thresholds_, iso.y_thresholds_)
