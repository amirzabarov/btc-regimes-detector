from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import RAW_COLUMN_NAMES


def _row_snapshot(
    frame: pd.DataFrame,
    index: Any,
    *,
    reason: str,
) -> dict[str, Any]:
    row = frame.loc[index]
    return {
        "index": int(index) if isinstance(index, int) else str(index),
        "reason": reason,
        "open_time": None if pd.isna(row[RAW_COLUMN_NAMES["open_time"]]) else str(
            row[RAW_COLUMN_NAMES["open_time"]]
        ),
        "open": None if pd.isna(row[RAW_COLUMN_NAMES["open"]]) else float(
            row[RAW_COLUMN_NAMES["open"]]
        ),
        "close": None if pd.isna(row[RAW_COLUMN_NAMES["close"]]) else float(
            row[RAW_COLUMN_NAMES["close"]]
        ),
    }


def clean_raw_data(
    source: pd.DataFrame,
    *,
    drop_columns: Sequence[str],
    max_continuity_ratio: float,
    min_anomaly_ratio: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Remove invalid/contaminated candles without rebuilding the source index."""
    if not source.index.is_unique:
        raise ValueError("Source index must be unique")
    if max_continuity_ratio <= 1:
        raise ValueError("max_continuity_ratio must be greater than 1")
    if min_anomaly_ratio <= max_continuity_ratio:
        raise ValueError(
            "min_anomaly_ratio must exceed max_continuity_ratio"
        )

    required = {
        RAW_COLUMN_NAMES["open_time"],
        RAW_COLUMN_NAMES["open"],
        RAW_COLUMN_NAMES["close"],
        *drop_columns,
    }
    missing = required.difference(source.columns)
    if missing:
        raise ValueError(f"Source data is missing columns: {sorted(missing)}")

    timestamps = pd.to_datetime(
        source[RAW_COLUMN_NAMES["open_time"]],
        errors="coerce",
    )
    valid_time = timestamps.notna()
    valid_timestamps = timestamps.loc[valid_time]
    if not valid_timestamps.is_monotonic_increasing:
        raise ValueError("Valid source timestamps must be monotonic increasing")

    invalid_time_indices = source.index[~valid_time].tolist()
    dropped = [
        _row_snapshot(source, index, reason="invalid_open_time")
        for index in invalid_time_indices
    ]
    working = source.loc[valid_time].copy()
    timestamps = valid_timestamps.copy()

    duplicate_mask = timestamps.duplicated(keep=False)
    duplicate_times = timestamps.loc[duplicate_mask].drop_duplicates().tolist()
    unique_anchor_mask = ~duplicate_mask
    continuity_limit = math.log(max_continuity_ratio)
    anomaly_limit = math.log(min_anomaly_ratio)
    duplicate_drop_indices: list[Any] = []

    for duplicate_time in duplicate_times:
        group_indices = timestamps.index[timestamps == duplicate_time].tolist()
        before = timestamps.loc[
            unique_anchor_mask & (timestamps < duplicate_time)
        ]
        after = timestamps.loc[
            unique_anchor_mask & (timestamps > duplicate_time)
        ]
        if before.empty or after.empty:
            raise ValueError(
                f"Duplicate timestamp lacks continuity anchors: {duplicate_time}"
            )

        anchor_indices = [before.index[-1], after.index[0]]
        anchor_closes = working.loc[
            anchor_indices, RAW_COLUMN_NAMES["close"]
        ].astype(float)
        if (anchor_closes <= 0).any():
            raise ValueError("Continuity anchor closes must be positive")

        scores: dict[Any, float] = {}
        for index in group_indices:
            close = float(working.at[index, RAW_COLUMN_NAMES["close"]])
            if close <= 0:
                scores[index] = math.inf
                continue
            scores[index] = max(
                abs(math.log(close / anchor_close))
                for anchor_close in anchor_closes
            )

        continuous = [
            index for index, score in scores.items() if score <= continuity_limit
        ]
        anomalous = [
            index for index, score in scores.items() if score >= anomaly_limit
        ]
        if len(continuous) != 1 or len(anomalous) != len(group_indices) - 1:
            raise ValueError(
                "Duplicate timestamp cannot be resolved unambiguously: "
                f"{duplicate_time}, scores={scores}"
            )

        keep_index = continuous[0]
        to_drop = [index for index in group_indices if index != keep_index]
        duplicate_drop_indices.extend(to_drop)
        dropped.extend(
            _row_snapshot(source, index, reason="duplicate_price_discontinuity")
            for index in to_drop
        )

    if duplicate_drop_indices:
        working = working.drop(index=duplicate_drop_indices)

    cleaned_timestamps = pd.to_datetime(
        working[RAW_COLUMN_NAMES["open_time"]], errors="raise"
    )
    if cleaned_timestamps.duplicated().any():
        raise ValueError("Cleaned timestamps must be unique")
    if not cleaned_timestamps.is_monotonic_increasing:
        raise ValueError("Cleaned timestamps must be monotonic increasing")

    cleaned = working.drop(columns=list(drop_columns))
    if not cleaned.index.is_unique:
        raise ValueError("Cleaned index must remain unique")
    all_drop_indices = invalid_time_indices + duplicate_drop_indices
    expected_index = source.index[~source.index.isin(all_drop_indices)]
    if not cleaned.index.equals(expected_index):
        raise ValueError("Cleaning changed the order of retained source indices")

    report = {
        "rows_in": int(len(source)),
        "rows_out": int(len(cleaned)),
        "rows_dropped": int(len(dropped)),
        "invalid_timestamp_rows_dropped": int((~valid_time).sum()),
        "duplicate_timestamp_groups_resolved": int(len(duplicate_times)),
        "columns_dropped": list(drop_columns),
        "max_continuity_ratio": float(max_continuity_ratio),
        "min_anomaly_ratio": float(min_anomaly_ratio),
        "dropped_rows": dropped,
    }
    return cleaned, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the source BTC candle file")
    parser.add_argument("--input", required=True, help="Source CSV path")
    parser.add_argument("--output", required=True, help="Clean parquet path")
    parser.add_argument("--report", required=True, help="Cleaning JSON report path")
    parser.add_argument("--drop-columns", required=True, nargs="+")
    parser.add_argument("--max-continuity-ratio", required=True, type=float)
    parser.add_argument("--min-anomaly-ratio", required=True, type=float)
    args = parser.parse_args()

    source = pd.read_csv(args.input)
    cleaned, report = clean_raw_data(
        source,
        drop_columns=args.drop_columns,
        max_continuity_ratio=args.max_continuity_ratio,
        min_anomaly_ratio=args.min_anomaly_ratio,
    )

    output_path = Path(args.output)
    report_path = Path(args.report)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(output_path, index=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        f"Cleaned raw data: {report['rows_in']} -> {report['rows_out']} rows; "
        f"dropped {report['rows_dropped']} rows and {report['columns_dropped']}"
    )


if __name__ == "__main__":
    main()
