from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler

from core.config import FEATURE_GROUPS


class CausalJumpModelExperiment:
    """Train-only centroids assigned online with a fixed jump penalty."""

    def __init__(self, *, feature_columns: list[str], direction_feature: str,
                 volatility_feature: str, n_components: int, n_init: int,
                 max_iter: int, tol: float, switching_penalty: float,
                 seed: int) -> None:
        if len(feature_columns) < 2 or len(set(feature_columns)) != len(feature_columns):
            raise ValueError("Jump model requires at least two unique features")
        if direction_feature not in feature_columns or volatility_feature not in feature_columns:
            raise ValueError("Canonicalization features must be selected features")
        if direction_feature == volatility_feature:
            raise ValueError("Direction and volatility features must differ")
        if n_components < 2 or n_init < 1 or max_iter < 1 or tol <= 0:
            raise ValueError("n_components, n_init, max_iter, and tol must be positive")
        if switching_penalty < 0 or not np.isfinite(switching_penalty):
            raise ValueError("switching_penalty must be a finite non-negative number")
        self.feature_columns = feature_columns
        self.direction_feature = direction_feature
        self.volatility_feature = volatility_feature
        self.n_components = n_components
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.switching_penalty = float(switching_penalty)
        self.seed = seed

    def _matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns).difference(data.columns)
        if missing:
            raise ValueError(f"Jump model features are missing: {sorted(missing)}")
        matrix = data.loc[:, self.feature_columns]
        if not np.isfinite(matrix.to_numpy(dtype=float)).all():
            raise ValueError("Jump model features must be finite")
        return matrix

    def fit(self, train: pd.DataFrame) -> "CausalJumpModelExperiment":
        matrix = self._matrix(train)
        if len(matrix) < self.n_components:
            raise ValueError("Training data has fewer rows than states")
        self.scaler_ = RobustScaler()
        scaled = self.scaler_.fit_transform(matrix)
        self.model_ = KMeans(n_clusters=self.n_components, n_init=self.n_init,
                             max_iter=self.max_iter, tol=self.tol,
                             random_state=self.seed, algorithm="lloyd").fit(scaled)
        raw_centers = self.scaler_.inverse_transform(self.model_.cluster_centers_)
        direction_position = self.feature_columns.index(self.direction_feature)
        volatility_position = self.feature_columns.index(self.volatility_feature)
        self.canonical_order_ = np.lexsort(
            (raw_centers[:, direction_position], raw_centers[:, volatility_position]))
        self.label_mapping_ = np.empty(self.n_components, dtype=int)
        self.label_mapping_[self.canonical_order_] = np.arange(self.n_components)
        self.centroids_ = self.model_.cluster_centers_[self.canonical_order_]
        self.state_centroids_ = raw_centers[self.canonical_order_]
        self.fit_indices_ = train.index.copy()
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "model_"):
            raise RuntimeError("The jump model must be fitted before predict")

    def _squared_distances(self, data: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        scaled = self.scaler_.transform(self._matrix(data))
        return ((scaled[:, None, :] - self.centroids_[None, :, :]) ** 2).sum(axis=2)

    def predict(self, data: pd.DataFrame) -> pd.Series:
        distances = self._squared_distances(data)
        labels = np.empty(len(distances), dtype=int)
        if len(labels):
            labels[0] = int(distances[0].argmin())
            for position in range(1, len(labels)):
                costs = distances[position].copy()
                costs[np.arange(self.n_components) != labels[position - 1]] += self.switching_penalty
                labels[position] = int(costs.argmin())
        return pd.Series(labels, index=data.index, name="regime")

    def predict_confidence(self, data: pd.DataFrame) -> np.ndarray:
        distances = self._squared_distances(data)
        if len(distances) == 0:
            return np.empty(0, dtype=float)
        nearest_two = np.partition(distances, kth=1, axis=1)[:, :2]
        nearest, second = nearest_two.min(axis=1), nearest_two.max(axis=1)
        return np.clip(1.0 - nearest / np.maximum(second, np.finfo(float).eps), 0.0, 1.0)

    def get_state(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "feature_columns": self.feature_columns,
            "scaler_center": self.scaler_.center_.tolist(),
            "scaler_scale": self.scaler_.scale_.tolist(),
            "state_centroids": self.state_centroids_.tolist(),
            "canonical_order": "volatility_then_direction_ascending",
            "switching_penalty": self.switching_penalty,
            "assignment": {"method": "online_greedy_squared_centroid_distance_plus_jump_penalty",
                           "uses_dynamic_programming": False, "uses_future_observations": False,
                           "initial_policy": "nearest_centroid", "state_scope": "reset_for_each_predict_call"},
            "kmeans": {"n_init": self.n_init, "max_iter": self.max_iter,
                       "tol": self.tol, "inertia": float(self.model_.inertia_),
                       "n_iter": int(self.model_.n_iter_)},
        }


def build_experiment(config: dict[str, Any], seed: int) -> CausalJumpModelExperiment:
    if config.get("preprocessing", {}).get("scaler") != "robust_train_only":
        raise ValueError("Jump model requires scaler: robust_train_only")
    if float(config.get("fit", {}).get("sample_fraction", 1.0)) != 1.0:
        raise ValueError("Jump model requires sample_fraction: 1.0")
    params = config.get("model", {}).get("params", {})
    selection = config.get("features", {})
    feature_columns = [column for group_name in selection.get("groups", [])
                       for column in FEATURE_GROUPS[str(group_name)]]
    feature_columns.extend(str(column) for column in selection.get("include", []))
    excluded = {str(column) for column in selection.get("exclude", [])}
    feature_columns = [column for column in feature_columns if column not in excluded]
    return CausalJumpModelExperiment(
        feature_columns=feature_columns, direction_feature=str(params["direction_feature"]),
        volatility_feature=str(params["volatility_feature"]),
        n_components=int(params.get("n_components", 4)), n_init=int(params.get("n_init", 20)),
        max_iter=int(params.get("max_iter", 300)), tol=float(params.get("tol", 1e-4)),
        switching_penalty=float(params["switching_penalty"]), seed=seed)
