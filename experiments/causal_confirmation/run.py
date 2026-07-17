from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.config import FEATURE_COLUMN_NAMES
from experiments.baseline.run import ManualRulesBaseline


class CausalConfirmationExperiment:
    """Confirm a new raw regime causally before changing the output regime."""

    def __init__(
        self,
        *,
        volatility_feature: str,
        direction_feature: str,
        high_volatility_quantile: float,
        bearish_quantile: float,
        bullish_quantile: float,
        confirmation_bars: int,
    ) -> None:
        if confirmation_bars < 1:
            raise ValueError("confirmation_bars must be at least 1")
        self.confirmation_bars = int(confirmation_bars)
        self.raw_model = ManualRulesBaseline(
            volatility_feature=volatility_feature,
            direction_feature=direction_feature,
            high_volatility_quantile=high_volatility_quantile,
            bearish_quantile=bearish_quantile,
            bullish_quantile=bullish_quantile,
        )

    def fit(self, train: pd.DataFrame) -> "CausalConfirmationExperiment":
        self.raw_model.fit(train)
        self.fit_indices_ = train.index.copy()
        return self

    def predict_raw(self, data: pd.DataFrame) -> pd.Series:
        return self.raw_model.predict(data).rename("raw_regime")

    def predict(self, data: pd.DataFrame) -> pd.Series:
        raw_labels = self.predict_raw(data)
        labels = self._confirm_labels(
            raw_labels.to_numpy(dtype=int),
            self.confirmation_bars,
        )
        return pd.Series(labels, index=data.index, name="regime")

    @staticmethod
    def _confirm_labels(raw_labels: np.ndarray, confirmation_bars: int) -> np.ndarray:
        """Apply a prefix-only confirmation filter to a sequential label array."""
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

    def get_state(self) -> dict[str, Any]:
        state = self.raw_model.get_state()
        state["temporal_confirmation"] = {
            "confirmation_bars": self.confirmation_bars,
            "initial_policy": "first_raw_label",
            "state_scope": "reset_for_each_predict_call",
            "causal": True,
        }
        return state


def build_experiment(
    config: dict[str, Any], seed: int
) -> CausalConfirmationExperiment:
    del seed  # This experiment is deterministic.
    preprocessing = config.get("preprocessing", {})
    if preprocessing.get("scaler", "none") != "none":
        raise ValueError("Causal confirmation only supports scaler: none")
    fit_config = config.get("fit", {})
    if float(fit_config.get("sample_fraction", 1.0)) != 1.0:
        raise ValueError("Causal confirmation requires sample_fraction: 1.0")

    params = config.get("model", {}).get("params", {})
    return CausalConfirmationExperiment(
        volatility_feature=str(
            params.get(
                "volatility_feature",
                FEATURE_COLUMN_NAMES["volatility_96"],
            )
        ),
        direction_feature=str(
            params.get(
                "direction_feature",
                FEATURE_COLUMN_NAMES["return_96"],
            )
        ),
        high_volatility_quantile=float(
            params.get("high_volatility_quantile", 0.75)
        ),
        bearish_quantile=float(params.get("bearish_quantile", 0.33)),
        bullish_quantile=float(params.get("bullish_quantile", 0.67)),
        confirmation_bars=int(params.get("confirmation_bars", 2)),
    )
