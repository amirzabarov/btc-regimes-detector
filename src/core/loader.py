from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from core.config import (
    DATASET_15M_FILE,
    FEATURES_DIR,
    RAW_15M_FILE,
    SOURCE_RAW_15M_FILE,
)


def _normalize_columns(columns: Sequence[str] | None) -> list[str] | None:
    if columns is None:
        return None
    if isinstance(columns, str):
        raise TypeError("columns must be a sequence of column names, not a string")

    selected = list(columns)
    if not selected:
        raise ValueError("columns must not be empty")
    return selected


def read_raw_15m(
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load the cleaned raw 15-minute BTC dataset used by the pipeline."""
    if RAW_15M_FILE is None or not Path(RAW_15M_FILE).exists():
        raise FileNotFoundError(f"Raw 15m data file not found: {RAW_15M_FILE}")

    selected = _normalize_columns(columns)
    data = pd.read_parquet(RAW_15M_FILE, columns=selected)
    return data if selected is None else data.loc[:, selected]


def read_source_raw_15m(
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load the immutable source CSV before the cleaning stage."""
    if SOURCE_RAW_15M_FILE is None or not Path(SOURCE_RAW_15M_FILE).exists():
        raise FileNotFoundError(
            f"Source raw 15m data file not found: {SOURCE_RAW_15M_FILE}"
        )

    selected = _normalize_columns(columns)
    data = pd.read_csv(SOURCE_RAW_15M_FILE, usecols=selected)
    return data if selected is None else data.loc[:, selected]


def read_dataset_15m(
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load the assembled 15-minute dataset as a pandas DataFrame."""
    if DATASET_15M_FILE is None or not Path(DATASET_15M_FILE).exists():
        raise FileNotFoundError(
            f"Dataset 15m file not found: {DATASET_15M_FILE}"
        )

    selected = _normalize_columns(columns)
    data = pd.read_parquet(DATASET_15M_FILE, columns=selected)
    return data if selected is None else data.loc[:, selected]


def read_features_15m(
    group_name: str,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load a 15-minute feature set by its group name."""
    if not group_name or Path(group_name).name != group_name:
        raise ValueError(f"Invalid feature group name: {group_name!r}")

    feature_file = FEATURES_DIR / f"{group_name}_15m.parquet"
    if not feature_file.exists():
        raise FileNotFoundError(
            f"Feature group 15m file not found: {feature_file}"
        )

    selected = _normalize_columns(columns)
    data = pd.read_parquet(feature_file, columns=selected)
    return data if selected is None else data.loc[:, selected]
