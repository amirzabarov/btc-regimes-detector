from __future__ import annotations

import unittest

import pandas as pd

from src.datasets.clean_raw import clean_raw_data


def candle(timestamp: str | None, close: float) -> dict[str, object]:
    return {
        "Open time": timestamp,
        "Open": close,
        "High": close + 1,
        "Low": close - 1,
        "Close": close,
        "Volume": 1.0,
        "Close time": timestamp,
        "Quote asset volume": close,
        "Number of trades": 1,
        "Taker buy base asset volume": 0.5,
        "Taker buy quote asset volume": close * 0.5,
        "Ignore": 0,
    }


class CleanRawDataTest(unittest.TestCase):
    def test_removes_invalid_and_discontinuous_duplicates(self) -> None:
        source = pd.DataFrame(
            [
                candle("2020-01-01 00:00:00", 100.0),
                candle("2020-01-01 00:15:00", 101.0),
                candle("2020-01-01 00:15:00", 1600.0),
                candle("2020-01-01 00:30:00", 102.0),
                candle("2020-01-01 00:30:00", 1590.0),
                candle("2020-01-01 00:45:00", 103.0),
                candle(None, 104.0),
            ]
        )

        cleaned, report = clean_raw_data(
            source,
            drop_columns=["Ignore"],
            max_continuity_ratio=1.1,
            min_anomaly_ratio=1.5,
        )

        self.assertEqual(cleaned.index.tolist(), [0, 1, 3, 5])
        self.assertNotIn("Ignore", cleaned.columns)
        self.assertFalse(pd.to_datetime(cleaned["Open time"]).duplicated().any())
        self.assertEqual(report["rows_dropped"], 3)
        self.assertEqual(report["invalid_timestamp_rows_dropped"], 1)
        self.assertEqual(report["duplicate_timestamp_groups_resolved"], 2)

    def test_rejects_ambiguous_duplicate(self) -> None:
        source = pd.DataFrame(
            [
                candle("2020-01-01 00:00:00", 100.0),
                candle("2020-01-01 00:15:00", 101.0),
                candle("2020-01-01 00:15:00", 102.0),
                candle("2020-01-01 00:30:00", 103.0),
            ]
        )

        with self.assertRaisesRegex(ValueError, "cannot be resolved"):
            clean_raw_data(
                source,
                drop_columns=["Ignore"],
                max_continuity_ratio=1.1,
                min_anomaly_ratio=1.5,
            )


if __name__ == "__main__":
    unittest.main()
