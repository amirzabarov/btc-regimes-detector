from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import Birch
from sklearn.preprocessing import StandardScaler

from core.config import FEATURE_GROUPS


class BirchRegimeExperiment:
    """Assign regimes with a train-fitted BIRCH clustering-feature tree."""

    def __init__(
        self,
        *,
        feature_columns: list[str],
        volatility_feature: str,
        direction_feature: str,
        n_clusters: int,
        threshold: float,
        branching_factor: int,
    ) -> None:
        if len(feature_columns) < 2 or len(set(feature_columns)) != len(feature_columns):
            raise ValueError("BIRCH requires at least two unique features")
        if volatility_feature not in feature_columns or direction_feature not in feature_columns:
            raise ValueError("Canonicalization features must be selected features")
        if volatility_feature == direction_feature:
            raise ValueError("Direction and volatility features must differ")
        if n_clusters < 2 or threshold <= 0 or branching_factor < 2:
            raise ValueError("n_clusters, threshold, and branching_factor must be positive")
        self.feature_columns = feature_columns
        self.volatility_feature = volatility_feature
        self.direction_feature = direction_feature
        self.n_clusters = n_clusters
        self.threshold = threshold
        self.branching_factor = branching_factor

    def _matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns).difference(data.columns)
        if missing:
            raise ValueError(f"BIRCH features are missing: {sorted(missing)}")
        matrix = data.loc[:, self.feature_columns]
        if not np.isfinite(matrix.to_numpy(dtype=float)).all():
            raise ValueError("BIRCH features must be finite")
        return matrix

    def fit(self, train: pd.DataFrame) -> "BirchRegimeExperiment":
        matrix = self._matrix(train)
        if len(matrix) < self.n_clusters:
            raise ValueError("Training data has fewer rows than clusters")
        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(matrix)
        self.model_ = Birch(
            threshold=self.threshold,
            branching_factor=self.branching_factor,
            n_clusters=self.n_clusters,
        ).fit(scaled)
        raw_labels = self.model_.predict(scaled)
        if len(np.unique(raw_labels)) != self.n_clusters:
            raise ValueError("BIRCH did not produce the requested number of regimes")
        self.label_centers_ = np.vstack(
            [scaled[raw_labels == label].mean(axis=0) for label in range(self.n_clusters)]
        )
        raw_centers = self.scaler_.inverse_transform(self.label_centers_)
        direction_position = self.feature_columns.index(self.direction_feature)
        volatility_position = self.feature_columns.index(self.volatility_feature)
        canonical_order = np.lexsort(
            (raw_centers[:, direction_position], raw_centers[:, volatility_position])
        )
        self.label_mapping_ = np.empty(self.n_clusters, dtype=int)
        self.label_mapping_[canonical_order] = np.arange(self.n_clusters)
        self.cluster_centers_ = raw_centers[canonical_order]
        self.fit_indices_ = train.index.copy()
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "model_"):
            raise RuntimeError("The BIRCH experiment must be fitted before predict")

    def predict(self, data: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        raw_labels = self.model_.predict(self.scaler_.transform(self._matrix(data)))
        return pd.Series(self.label_mapping_[raw_labels], index=data.index, name="regime")

    def predict_confidence(self, data: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        scaled = self.scaler_.transform(self._matrix(data))
        distances = np.linalg.norm(scaled[:, None, :] - self.label_centers_[None, :, :], axis=2)
        nearest_two = np.partition(distances, kth=1, axis=1)[:, :2]
        nearest = nearest_two.min(axis=1)
        second = nearest_two.max(axis=1)
        return np.clip(1.0 - nearest / np.maximum(second, np.finfo(float).eps), 0.0, 1.0)

    def get_state(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "feature_columns": self.feature_columns,
            "scaler_mean": self.scaler_.mean_.tolist(),
            "scaler_scale": self.scaler_.scale_.tolist(),
            "cluster_centers": self.cluster_centers_.tolist(),
            "n_subclusters": int(len(self.model_.subcluster_centers_)),
            "threshold": self.threshold,
            "branching_factor": self.branching_factor,
            "canonical_order": "volatility_then_direction_ascending",
        }


def build_experiment(config: dict[str, Any], seed: int) -> BirchRegimeExperiment:
    if config.get("preprocessing", {}).get("scaler") != "standard_train_only":
        raise ValueError("BIRCH requires scaler: standard_train_only")
    if float(config.get("fit", {}).get("sample_fraction", 1.0)) != 1.0:
        raise ValueError("BIRCH currently requires sample_fraction: 1.0")
    params = config.get("model", {}).get("params", {})
    selection = config.get("features", {})
    feature_columns: list[str] = []
    for group_name in selection.get("groups", []):
        feature_columns.extend(FEATURE_GROUPS[str(group_name)])
    feature_columns.extend(str(column) for column in selection.get("include", []))
    excluded = {str(column) for column in selection.get("exclude", [])}
    return BirchRegimeExperiment(
        feature_columns=[column for column in feature_columns if column not in excluded],
        volatility_feature=str(params["volatility_feature"]),
        direction_feature=str(params["direction_feature"]),
        n_clusters=int(params.get("n_clusters", 4)),
        threshold=float(params.get("threshold", 0.5)),
        branching_factor=int(params.get("branching_factor", 50)),
    )
