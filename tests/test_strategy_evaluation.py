from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.strategy_evaluation.run import _resolve_split, evaluate_cross_map_donchian, evaluate_variant


class StrategyEvaluationTest(unittest.TestCase):
    def test_position_is_shifted_and_zero_cost_is_explicit(self) -> None:
        frame = pd.DataFrame(
            {
                "Open time": pd.date_range("2024-01-01", periods=4, freq="15min"),
                "Close": [100.0, 110.0, 121.0, 121.0],
                "regime": [1, 1, 1, 1],
            }
        )
        result, metrics = evaluate_variant(frame, pd.Series([1, 1, 0, 0]), None)
        self.assertEqual(result["position"].tolist(), [0, 1, 1, 0])
        self.assertEqual(result["turnover"].tolist(), [0, 1, 0, 1])
        self.assertEqual(result["cost"].tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(metrics["trade_count"], 2)

    def test_test_map_requires_explicit_opt_in(self) -> None:
        with self.assertRaisesRegex(ValueError, "--include-test"):
            _resolve_split(Path("regimes_test.parquet"), include_test=False)
        self.assertEqual(_resolve_split(Path("regimes_test.parquet"), include_test=True), "test")

    def test_cross_map_requires_validation_and_honours_declared_gate(self) -> None:
        frame = pd.DataFrame(
            {
                "Open time": pd.date_range("2024-01-01", periods=100, freq="15min"),
                "Close": range(100, 200),
                "High": range(101, 201),
                "Low": range(99, 199),
                "regime": [1] * 100,
            }
        )
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "regimes_validation.parquet"
            frame.to_parquet(source)
            metrics = evaluate_cross_map_donchian([("map", source, {1})], root / "output")
            self.assertEqual(metrics["regime_gate"].tolist(), ["none", "1"])
            self.assertEqual(metrics["exposure"].tolist()[0], metrics["exposure"].tolist()[1])
        with self.assertRaisesRegex(ValueError, "Test evaluation"):
            evaluate_cross_map_donchian([("map", Path("regimes_test.parquet"), {1})], Path("unused"))
