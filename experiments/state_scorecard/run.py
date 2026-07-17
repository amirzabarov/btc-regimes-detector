from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


class StateScorecardExperiment:
    """Train-calibrated two-axis state scorecard with causal hysteresis."""

    labels = {
        0: "bearish_calm",
        1: "bullish_calm",
        2: "bearish_turbulent",
        3: "bullish_turbulent",
    }

    def __init__(
        self,
        *,
        trend_feature: str,
        range_feature: str,
        trend_entry_z: float,
        trend_exit_z: float,
        turbulent_entry_z: float,
        turbulent_exit_z: float,
        confirmation_bars: int = 1,
    ) -> None:
        if not 0 <= trend_exit_z < trend_entry_z:
            raise ValueError("trend hysteresis requires 0 <= exit < entry")
        if not 0 <= turbulent_exit_z < turbulent_entry_z:
            raise ValueError("range hysteresis requires 0 <= exit < entry")
        if confirmation_bars < 1:
            raise ValueError("confirmation_bars must be at least 1")
        self.trend_feature = trend_feature
        self.range_feature = range_feature
        self.trend_entry_z = float(trend_entry_z)
        self.trend_exit_z = float(trend_exit_z)
        self.turbulent_entry_z = float(turbulent_entry_z)
        self.turbulent_exit_z = float(turbulent_exit_z)
        self.confirmation_bars = int(confirmation_bars)

    def _matrix(self, data: pd.DataFrame) -> pd.DataFrame:
        columns = [self.trend_feature, self.range_feature]
        missing = set(columns).difference(data.columns)
        if missing:
            raise ValueError(f"Scorecard features are missing: {sorted(missing)}")
        matrix = data.loc[:, columns]
        if not np.isfinite(matrix.to_numpy(dtype=float)).all():
            raise ValueError("Scorecard features must be finite")
        return matrix

    @staticmethod
    def _robust_location_scale(values: pd.Series) -> tuple[float, float]:
        center = float(values.median())
        scale = float(values.quantile(0.75) - values.quantile(0.25))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Scorecard train IQR scale must be positive")
        return center, scale

    def fit(self, train: pd.DataFrame) -> "StateScorecardExperiment":
        matrix = self._matrix(train)
        self.trend_center_, self.trend_scale_ = self._robust_location_scale(
            matrix[self.trend_feature]
        )
        self.range_center_, self.range_scale_ = self._robust_location_scale(
            matrix[self.range_feature]
        )
        self.fit_indices_ = train.index.copy()
        return self

    def _scores(self, data: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        if not hasattr(self, "trend_center_"):
            raise RuntimeError("The scorecard must be fitted before predict")
        matrix = self._matrix(data)
        trend = (matrix[self.trend_feature].to_numpy(dtype=float) - self.trend_center_) / self.trend_scale_
        range_score = (matrix[self.range_feature].to_numpy(dtype=float) - self.range_center_) / self.range_scale_
        return trend, range_score

    @staticmethod
    def _label(bullish: bool, turbulent: bool) -> int:
        return (1 if bullish else 0) + (2 if turbulent else 0)

    def predict_raw(self, data: pd.DataFrame) -> pd.Series:
        trend, range_score = self._scores(data)
        labels = np.array([
            self._label(t >= 0.0, r >= 0.0) for t, r in zip(trend, range_score)
        ], dtype=int)
        return pd.Series(labels, index=data.index, name="raw_regime")

    def _predict_hysteresis(self, data: pd.DataFrame) -> pd.Series:
        trend, range_score = self._scores(data)
        if len(data) == 0:
            return pd.Series([], dtype=int, index=data.index, name="regime")
        labels = np.empty(len(data), dtype=int)
        # State is deliberately initialized anew for every split/predict call.
        bullish, turbulent = trend[0] >= 0.0, range_score[0] >= 0.0
        labels[0] = self._label(bullish, turbulent)
        for position in range(1, len(data)):
            if bullish:
                bullish = not (trend[position] <= -self.trend_exit_z)
            else:
                bullish = trend[position] >= self.trend_entry_z
            if turbulent:
                turbulent = not (range_score[position] <= self.turbulent_exit_z)
            else:
                turbulent = range_score[position] >= self.turbulent_entry_z
            labels[position] = self._label(bullish, turbulent)
        return pd.Series(labels, index=data.index, name="regime")

    @staticmethod
    def _confirm_labels(raw_labels: np.ndarray, confirmation_bars: int) -> np.ndarray:
        """Publish a state change only after a prefix-only fixed confirmation."""
        raw_labels = np.asarray(raw_labels, dtype=int)
        if raw_labels.ndim != 1:
            raise ValueError("raw_labels must be one-dimensional")
        if confirmation_bars < 1:
            raise ValueError("confirmation_bars must be at least 1")
        if len(raw_labels) == 0 or confirmation_bars == 1:
            return raw_labels.copy()

        confirmed = np.empty_like(raw_labels)
        active = int(raw_labels[0])
        pending = active
        pending_count = 0
        confirmed[0] = active
        for position in range(1, len(raw_labels)):
            candidate = int(raw_labels[position])
            if candidate == active:
                pending = active
                pending_count = 0
            elif candidate == pending:
                pending_count += 1
            else:
                pending = candidate
                pending_count = 1
            if pending_count >= confirmation_bars:
                active = pending
                pending_count = 0
            confirmed[position] = active
        return confirmed

    def predict(self, data: pd.DataFrame) -> pd.Series:
        raw_scorecard_state = self._predict_hysteresis(data)
        labels = self._confirm_labels(
            raw_scorecard_state.to_numpy(dtype=int), self.confirmation_bars
        )
        return pd.Series(labels, index=data.index, name="regime")

    def predict_confidence(self, data: pd.DataFrame) -> np.ndarray:
        trend, range_score = self._scores(data)
        # A bounded score distance, independent of any observations after t.
        return np.tanh(np.maximum(np.abs(trend), np.abs(range_score)))

    def get_state(self) -> dict[str, Any]:
        if not hasattr(self, "trend_center_"):
            raise RuntimeError("The scorecard must be fitted before state export")
        return {
            "labels": self.labels,
            "features": {"slow_trend": self.trend_feature, "range_state": self.range_feature},
            "train_only_robust_statistics": {
                "slow_trend": {"location_median": self.trend_center_, "scale_iqr": self.trend_scale_},
                "range_state": {"location_median": self.range_center_, "scale_iqr": self.range_scale_},
            },
            "hysteresis": {
                "trend_entry_z": self.trend_entry_z,
                "trend_exit_z": self.trend_exit_z,
                "turbulent_entry_z": self.turbulent_entry_z,
                "turbulent_exit_z": self.turbulent_exit_z,
                "state_scope": "reset_for_each_predict_call",
                "causal": True,
                "uses_future_observations": False,
                "rolling_centering": False,
            },
            "temporal_confirmation": {
                "confirmation_bars": self.confirmation_bars,
                "input": "causal_hysteresis_state",
                "initial_policy": "first_hysteresis_label",
                "state_scope": "reset_for_each_predict_call",
                "causal": True,
                "uses_future_observations": False,
            },
        }


def build_experiment(config: dict[str, Any], seed: int) -> StateScorecardExperiment:
    del seed
    if config.get("preprocessing", {}).get("scaler") != "robust_train_only":
        raise ValueError("State scorecard requires scaler: robust_train_only")
    if float(config.get("fit", {}).get("sample_fraction", 1.0)) != 1.0:
        raise ValueError("State scorecard requires sample_fraction: 1.0")
    params = config.get("model", {}).get("params", {})
    return StateScorecardExperiment(
        trend_feature=str(params["trend_feature"]), range_feature=str(params["range_feature"]),
        trend_entry_z=float(params["trend_entry_z"]), trend_exit_z=float(params["trend_exit_z"]),
        turbulent_entry_z=float(params["turbulent_entry_z"]),
        turbulent_exit_z=float(params["turbulent_exit_z"]),
        confirmation_bars=int(params.get("confirmation_bars", 1)),
    )
