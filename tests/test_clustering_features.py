import unittest

import numpy as np
import pandas as pd

from core.config import FEATURE_GROUPS
from features.market_structure_features import build_market_structure_features
from features.flow_features import build_flow_features
from features.regime_dynamics_features import build_regime_dynamics_features
from features.trend_features import build_trend_features


def sample_raw(rows: int = 260) -> pd.DataFrame:
    index = pd.Index(np.arange(1000, 1000 + rows) * 3, name="source_index")
    close = pd.Series(40000 + np.linspace(0, 2000, rows), index=index)
    return pd.DataFrame(
        {
            "Open time": pd.date_range("2024-01-01", periods=rows, freq="15min"),
            "Open": close - 5,
            "High": close + 15,
            "Low": close - 20,
            "Close": close,
            "Volume": np.linspace(10, 100, rows),
            "Quote asset volume": np.linspace(400000, 4200000, rows),
            "Number of trades": np.arange(1, rows + 1),
            "Taker buy base asset volume": np.linspace(4, 55, rows),
            "Taker buy quote asset volume": np.linspace(160000, 2200000, rows),
        },
        index=index,
    )


class ClusteringFeatureTest(unittest.TestCase):
    def test_groups_are_registered_and_preserve_source_index(self):
        raw = sample_raw()
        trend = build_trend_features(raw)
        structure = build_market_structure_features(raw)
        flow = build_flow_features(raw)
        dynamics = build_regime_dynamics_features(raw)

        self.assertEqual(list(trend.columns), FEATURE_GROUPS["trend_features"])
        self.assertEqual(
            list(structure.columns), FEATURE_GROUPS["market_structure_features"]
        )
        self.assertTrue(trend.index.equals(raw.index))
        self.assertTrue(structure.index.equals(raw.index))
        self.assertEqual(list(flow.columns), FEATURE_GROUPS["flow_features"])
        self.assertTrue(flow.index.equals(raw.index))
        self.assertEqual(
            list(dynamics.columns), FEATURE_GROUPS["regime_dynamics_features"]
        )
        self.assertTrue(dynamics.index.equals(raw.index))
        self.assertTrue(trend.iloc[192:].notna().all().all())
        self.assertTrue(structure.iloc[192:].notna().all().all())
        self.assertTrue(flow.iloc[192:].notna().all().all())
        self.assertTrue(dynamics.iloc[384:].notna().all().all())

    def test_features_do_not_change_before_a_later_raw_mutation(self):
        raw = sample_raw()
        changed = raw.copy()
        changed.iloc[-1, changed.columns.get_loc("Close")] *= 2
        changed.iloc[-1, changed.columns.get_loc("Volume")] *= 5

        before_trend = build_trend_features(raw)
        after_trend = build_trend_features(changed)
        before_structure = build_market_structure_features(raw)
        after_structure = build_market_structure_features(changed)
        before_flow = build_flow_features(raw)
        after_flow = build_flow_features(changed)
        before_dynamics = build_regime_dynamics_features(raw)
        after_dynamics = build_regime_dynamics_features(changed)

        pd.testing.assert_frame_equal(before_trend.iloc[:-1], after_trend.iloc[:-1])
        pd.testing.assert_frame_equal(
            before_structure.iloc[:-1], after_structure.iloc[:-1]
        )
        pd.testing.assert_frame_equal(before_flow.iloc[:-1], after_flow.iloc[:-1])
        pd.testing.assert_frame_equal(
            before_dynamics.iloc[:-1], after_dynamics.iloc[:-1]
        )

    def test_dynamics_definitions_use_causal_rolling_windows(self):
        raw = sample_raw(rows=400)
        dynamics = build_regime_dynamics_features(raw)
        returns = np.log(raw["Close"] / raw["Close"].shift(1))
        expected_downside = np.sqrt(returns.clip(upper=0).pow(2).rolling(384).mean())
        expected_flow_change = (
            (2 * raw["Taker buy base asset volume"] / raw["Volume"] - 1).rolling(16).mean()
            - (2 * raw["Taker buy base asset volume"] / raw["Volume"] - 1).rolling(96).mean()
        )
        pd.testing.assert_series_equal(
            dynamics["downside_semivolatility_384"], expected_downside,
            check_names=False,
        )
        pd.testing.assert_series_equal(
            dynamics["signed_flow_imbalance_change_16_96"], expected_flow_change,
            check_names=False,
        )


if __name__ == "__main__":
    unittest.main()
