from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from core.config import FEATURE_GROUPS


class DBSCANRegimeExperiment:
    """Train DBSCAN once and assign future points from its core samples only."""

    def __init__(
        self,
        *,
        feature_columns: list[str],
        volatility_feature: str,
        direction_feature: str,
        epsilon: float,
        min_samples: int,
    ) -> None:
        if len(feature_columns) < 2 or len(set(feature_columns)) != len(feature_columns):
            raise ValueError("DBSCAN requires at least two unique features")
        if volatility_feature not in feature_columns or direction_feature not in feature_columns:
            raise ValueError("Canonicalization features must be selected features")
        if volatility_feature == direction_feature:
            raise ValueError("Direction and volatility features must differ")
        if epsilon <= 0 or min_samples < 2:
            raise ValueError("epsilon must be positive and min_samples must be at least 2")
        self.feature_columns = feature_columns
        self.volatility_feature = volatility_feature
        self.direction_feature = direction_feature
        self.epsilon = epsilon
        self.min_samples = min_samples

    def _matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns).difference(data.columns)
        if missing:
            raise ValueError(f"DBSCAN features are missing: {sorted(missing)}")
        matrix = data.loc[:, self.feature_columns]
        if not np.isfinite(matrix.to_numpy(dtype=float)).all():
            raise ValueError("DBSCAN features must be finite")
        return matrix

    def fit(self, train: pd.DataFrame) -> "DBSCANRegimeExperiment":
        matrix = self._matrix(train)
        if len(matrix) < self.min_samples:
            raise ValueError("Training data has fewer rows than min_samples")
        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(matrix)
        self.model_ = DBSCAN(eps=self.epsilon, min_samples=self.min_samples).fit(scaled)
        core_positions = np.asarray(self.model_.core_sample_indices_, dtype=int)
        core_raw_labels = self.model_.labels_[core_positions]
        if len(core_positions) == 0 or np.any(core_raw_labels < 0):
            raise ValueError("DBSCAN did not retain labelled core samples")

        raw_labels = np.unique(core_raw_labels)
        raw_centers = np.vstack(
            [self.scaler_.inverse_transform(scaled[self.model_.labels_ == label]).mean(axis=0)
             for label in raw_labels]
        )
        direction_position = self.feature_columns.index(self.direction_feature)
        volatility_position = self.feature_columns.index(self.volatility_feature)
        canonical_order = np.lexsort(
            (raw_centers[:, direction_position], raw_centers[:, volatility_position])
        )
        self.label_mapping_ = {int(raw_labels[position]): int(rank)
                               for rank, position in enumerate(canonical_order)}
        self.cluster_centers_ = raw_centers[canonical_order]
        self.core_scaled_ = scaled[core_positions]
        self.core_regimes_ = np.array(
            [self.label_mapping_[int(label)] for label in core_raw_labels], dtype=int
        )
        self.neighbors_ = NearestNeighbors(n_neighbors=1).fit(self.core_scaled_)
        self.fit_indices_ = train.index.copy()
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "neighbors_"):
            raise RuntimeError("The DBSCAN experiment must be fitted before predict")

    def _assign(self, data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        self._check_fitted()
        scaled = self.scaler_.transform(self._matrix(data))
        distances, positions = self.neighbors_.kneighbors(scaled, return_distance=True)
        distances = distances[:, 0]
        labels = self.core_regimes_[positions[:, 0]].copy()
        labels[distances > self.epsilon] = -1
        return labels, distances

    def predict(self, data: pd.DataFrame) -> pd.Series:
        labels, _ = self._assign(data)
        return pd.Series(labels, index=data.index, name="regime")

    def predict_confidence(self, data: pd.DataFrame) -> np.ndarray:
        labels, distances = self._assign(data)
        confidence = np.clip(1.0 - distances / self.epsilon, 0.0, 1.0)
        confidence[labels < 0] = 0.0
        return confidence

    def get_state(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "feature_columns": self.feature_columns,
            "scaler_mean": self.scaler_.mean_.tolist(),
            "scaler_scale": self.scaler_.scale_.tolist(),
            "cluster_centers": self.cluster_centers_.tolist(),
            "n_clusters": int(len(self.label_mapping_)),
            "n_core_samples": int(len(self.core_scaled_)),
            "epsilon": self.epsilon,
            "min_samples": self.min_samples,
            "noise_label": -1,
            "out_of_sample_assignment": "nearest_train_core_within_epsilon",
            "canonical_order": "volatility_then_direction_ascending",
        }


def build_experiment(config: dict[str, Any], seed: int) -> DBSCANRegimeExperiment:
    del seed
    if config.get("preprocessing", {}).get("scaler") != "standard_train_only":
        raise ValueError("DBSCAN requires scaler: standard_train_only")
    if float(config.get("fit", {}).get("sample_fraction", 1.0)) != 1.0:
        raise ValueError("DBSCAN currently requires sample_fraction: 1.0")
    params = config.get("model", {}).get("params", {})
    selection = config.get("features", {})
    feature_columns: list[str] = []
    for group_name in selection.get("groups", []):
        feature_columns.extend(FEATURE_GROUPS[str(group_name)])
    feature_columns.extend(str(column) for column in selection.get("include", []))
    excluded = {str(column) for column in selection.get("exclude", [])}
    return DBSCANRegimeExperiment(
        feature_columns=[column for column in feature_columns if column not in excluded],
        volatility_feature=str(params["volatility_feature"]),
        direction_feature=str(params["direction_feature"]),
        epsilon=float(params["epsilon"]),
        min_samples=int(params["min_samples"]),
    )
