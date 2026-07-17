from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


class KMeansRegimeExperiment:
    """Assign regimes by train-fitted centroids in a standardized feature space."""

    def __init__(
        self,
        *,
        direction_feature: str,
        volatility_feature: str,
        n_clusters: int,
        n_init: int,
        max_iter: int,
        tol: float,
        algorithm: str,
        seed: int,
    ) -> None:
        if direction_feature == volatility_feature:
            raise ValueError("Direction and volatility features must differ")
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2")
        if n_init < 1 or max_iter < 1 or tol <= 0:
            raise ValueError("n_init, max_iter, and tol must be positive")
        if algorithm not in {"lloyd", "elkan"}:
            raise ValueError("algorithm must be 'lloyd' or 'elkan'")

        self.direction_feature = direction_feature
        self.volatility_feature = volatility_feature
        self.feature_columns = [direction_feature, volatility_feature]
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.algorithm = algorithm
        self.seed = seed

    def _matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        missing = set(self.feature_columns).difference(data.columns)
        if missing:
            raise ValueError(f"KMeans features are missing: {sorted(missing)}")
        matrix = data.loc[:, self.feature_columns]
        values = matrix.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("KMeans features must be finite")
        return matrix

    def fit(self, train: pd.DataFrame) -> "KMeansRegimeExperiment":
        matrix = self._matrix(train)
        if len(matrix) < self.n_clusters:
            raise ValueError("Training data has fewer rows than clusters")

        self.scaler_ = StandardScaler()
        scaled = self.scaler_.fit_transform(matrix)
        self.model_ = KMeans(
            n_clusters=self.n_clusters,
            init="k-means++",
            n_init=self.n_init,
            max_iter=self.max_iter,
            tol=self.tol,
            random_state=self.seed,
            algorithm=self.algorithm,
        ).fit(scaled)

        raw_centers = self.scaler_.inverse_transform(self.model_.cluster_centers_)
        direction_position = self.feature_columns.index(self.direction_feature)
        volatility_position = self.feature_columns.index(self.volatility_feature)
        canonical_order = np.lexsort(
            (
                raw_centers[:, direction_position],
                raw_centers[:, volatility_position],
            )
        )
        self.label_mapping_ = np.empty(self.n_clusters, dtype=int)
        self.label_mapping_[canonical_order] = np.arange(self.n_clusters)
        self.cluster_centers_ = raw_centers[canonical_order]
        self.fit_indices_ = train.index.copy()
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "model_"):
            raise RuntimeError("The KMeans experiment must be fitted before predict")

    def predict(self, data: pd.DataFrame) -> pd.Series:
        self._check_fitted()
        matrix = self._matrix(data)
        scaled = self.scaler_.transform(matrix)
        raw_labels = self.model_.predict(scaled)
        labels = self.label_mapping_[raw_labels]
        return pd.Series(labels, index=data.index, name="regime")

    def predict_confidence(self, data: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        matrix = self._matrix(data)
        distances = self.model_.transform(self.scaler_.transform(matrix))
        nearest_two = np.partition(distances, kth=1, axis=1)[:, :2]
        nearest = nearest_two.min(axis=1)
        second = nearest_two.max(axis=1)
        confidence = 1.0 - nearest / np.maximum(second, np.finfo(float).eps)
        return np.clip(confidence, 0.0, 1.0)

    def get_state(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "feature_columns": self.feature_columns,
            "scaler_mean": self.scaler_.mean_.tolist(),
            "scaler_scale": self.scaler_.scale_.tolist(),
            "cluster_centers": self.cluster_centers_.tolist(),
            "canonical_order": "volatility_then_direction_ascending",
            "inertia": float(self.model_.inertia_),
            "n_iter": int(self.model_.n_iter_),
        }


def build_experiment(config: dict[str, Any], seed: int) -> KMeansRegimeExperiment:
    preprocessing = config.get("preprocessing", {})
    if preprocessing.get("scaler") != "standard_train_only":
        raise ValueError("KMeans requires scaler: standard_train_only")
    fit_config = config.get("fit", {})
    if float(fit_config.get("sample_fraction", 1.0)) != 1.0:
        raise ValueError("KMeans currently requires sample_fraction: 1.0")

    params = config.get("model", {}).get("params", {})
    return KMeansRegimeExperiment(
        direction_feature=str(params["direction_feature"]),
        volatility_feature=str(params["volatility_feature"]),
        n_clusters=int(params.get("n_clusters", 4)),
        n_init=int(params.get("n_init", 20)),
        max_iter=int(params.get("max_iter", 300)),
        tol=float(params.get("tol", 1e-4)),
        algorithm=str(params.get("algorithm", "lloyd")),
        seed=seed,
    )
