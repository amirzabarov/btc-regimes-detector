from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kruskal


def _mapping_value(mapping: Mapping, key: Any) -> Any:
    if key in mapping:
        return mapping[key]
    return mapping[str(key)]


def _describe(series: pd.Series) -> dict[str, Any]:
    values = series.dropna()
    if values.empty:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "std": None,
            "q05": None,
            "q25": None,
            "q75": None,
            "q95": None,
        }
    return {
        "count": int(len(values)),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std()) if len(values) > 1 else None,
        "q05": float(values.quantile(0.05)),
        "q25": float(values.quantile(0.25)),
        "q75": float(values.quantile(0.75)),
        "q95": float(values.quantile(0.95)),
    }


def _duration_statistics(
    lengths: np.ndarray,
    short_run_threshold: int,
) -> dict[str, Any]:
    total_observations = int(lengths.sum())
    short_lengths = lengths[lengths <= short_run_threshold]
    return {
        "n_runs": int(len(lengths)),
        "mean": float(np.mean(lengths)),
        "median": float(np.median(lengths)),
        "std": float(np.std(lengths, ddof=1)) if len(lengths) > 1 else None,
        "q25": float(np.quantile(lengths, 0.25)),
        "q75": float(np.quantile(lengths, 0.75)),
        "q95": float(np.quantile(lengths, 0.95)),
        "max": int(np.max(lengths)),
        "singleton_run_fraction": float(np.mean(lengths == 1)),
        "short_run_fraction": float(np.mean(lengths <= short_run_threshold)),
        "observation_share_in_short_runs": (
            float(short_lengths.sum() / total_observations)
            if total_observations
            else 0.0
        ),
    }


def _kruskal_by_regime(
    df: pd.DataFrame,
    regime_col: str,
    column: str,
) -> dict[str, Any]:
    groups = [
        group[column].dropna().to_numpy()
        for _, group in df.groupby(regime_col, sort=True)
    ]
    groups = [group for group in groups if len(group) > 0]
    n_observations = int(sum(len(group) for group in groups))
    n_groups = len(groups)
    empty_result = {
        "statistic": None,
        "p_value": None,
        "epsilon_squared": None,
        "n_groups": int(n_groups),
        "n_observations": n_observations,
    }
    if n_groups < 2 or n_observations <= n_groups:
        return empty_result
    try:
        statistic, p_value = kruskal(*groups)
    except ValueError:
        return empty_result

    epsilon_squared = (statistic - n_groups + 1) / (
        n_observations - n_groups
    )
    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "epsilon_squared": float(np.clip(epsilon_squared, 0.0, 1.0)),
        "n_groups": int(n_groups),
        "n_observations": n_observations,
    }


def _separation_by_regime(
    df: pd.DataFrame,
    regime_col: str,
    column: str,
) -> dict[str, Any]:
    statistics = {
        int(label): {
            "mean": float(values.mean()),
            "median": float(values.median()),
        }
        for label, group in df.groupby(regime_col, sort=True)
        if not (values := group[column].dropna()).empty
    }
    if not statistics:
        return {
            "mean_range": None,
            "median_range": None,
            "min_mean_label": None,
            "max_mean_label": None,
        }
    mean_values = {label: item["mean"] for label, item in statistics.items()}
    median_values = {
        label: item["median"] for label, item in statistics.items()
    }
    return {
        "mean_range": float(max(mean_values.values()) - min(mean_values.values())),
        "median_range": float(
            max(median_values.values()) - min(median_values.values())
        ),
        "min_mean_label": int(min(mean_values, key=mean_values.get)),
        "max_mean_label": int(max(mean_values, key=mean_values.get)),
    }


def _time_quality(
    df: pd.DataFrame,
    timestamp_col: str | None,
) -> tuple[dict[str, Any], pd.Series | None]:
    if timestamp_col is None or timestamp_col not in df.columns:
        return {"available": False}, None

    timestamps = pd.to_datetime(df[timestamp_col], errors="coerce")
    invalid_count = int(timestamps.isna().sum())
    result: dict[str, Any] = {
        "available": True,
        "column": timestamp_col,
        "invalid_count": invalid_count,
        "duplicate_count": int(timestamps.duplicated().sum()),
        "monotonic_increasing": bool(timestamps.is_monotonic_increasing),
        "start": (
            timestamps.dropna().iloc[0].isoformat()
            if not timestamps.dropna().empty
            else None
        ),
        "end": (
            timestamps.dropna().iloc[-1].isoformat()
            if not timestamps.dropna().empty
            else None
        ),
    }
    if invalid_count or len(timestamps) < 2 or not timestamps.is_monotonic_increasing:
        result.update(
            {
                "inferred_interval_seconds": None,
                "irregular_gap_count": None,
                "max_gap_seconds": None,
                "max_gap_multiple": None,
            }
        )
        return result, timestamps

    gaps = timestamps.diff().dropna().dt.total_seconds()
    interval = float(gaps.median())
    irregular = ~np.isclose(gaps.to_numpy(dtype=float), interval)
    max_gap = float(gaps.max())
    result.update(
        {
            "inferred_interval_seconds": interval,
            "irregular_gap_count": int(irregular.sum()),
            "max_gap_seconds": max_gap,
            "max_gap_multiple": max_gap / interval if interval > 0 else None,
        }
    )
    return result, timestamps


def _temporal_stability(
    regimes: np.ndarray,
    labels: list[int],
    overall_shares: np.ndarray,
    timestamps: pd.Series | None,
    n_blocks: int,
) -> dict[str, Any]:
    blocks = []
    total_variation_values = []
    missing_label_blocks = 0
    positions = np.array_split(np.arange(len(regimes)), min(n_blocks, len(regimes)))

    for block_number, block_positions in enumerate(positions):
        block_regimes = regimes[block_positions]
        counts = np.array(
            [np.sum(block_regimes == label) for label in labels],
            dtype=float,
        )
        shares = counts / len(block_positions)
        total_variation = float(0.5 * np.abs(shares - overall_shares).sum())
        missing_labels = [
            int(label) for label, count in zip(labels, counts) if count == 0
        ]
        missing_label_blocks += int(bool(missing_labels))
        block = {
            "block": int(block_number),
            "start_position": int(block_positions[0]),
            "end_position": int(block_positions[-1]),
            "n_observations": int(len(block_positions)),
            "occupancy": {
                int(label): float(share)
                for label, share in zip(labels, shares)
            },
            "total_variation_to_overall": total_variation,
            "missing_labels": missing_labels,
        }
        if timestamps is not None and not timestamps.isna().any():
            block["start_time"] = timestamps.iloc[block_positions[0]].isoformat()
            block["end_time"] = timestamps.iloc[block_positions[-1]].isoformat()
        blocks.append(block)
        total_variation_values.append(total_variation)

    return {
        "n_blocks": int(len(blocks)),
        "mean_occupancy_total_variation": float(np.mean(total_variation_values)),
        "max_occupancy_total_variation": float(np.max(total_variation_values)),
        "blocks_with_missing_labels": int(missing_label_blocks),
        "blocks": blocks,
    }


def validate_regimes(
    data: pd.DataFrame,
    regime_col: str = "regime",
    forward_horizons: tuple[int, ...] = (1, 16, 96),
    timestamp_col: str | None = "Open time",
    temporal_blocks: int = 4,
    short_run_threshold: int = 4,
) -> dict[str, Any]:
    """Validate regimes on sequential OHLCV candles.

    Forward-looking metrics are evaluation-only and must never be model inputs.
    The implementation is linear in the number of rows for each horizon and
    intentionally avoids resampling, pairwise tests, and model-specific scores.
    """
    if temporal_blocks < 1:
        raise ValueError("temporal_blocks must be positive")
    if short_run_threshold < 1:
        raise ValueError("short_run_threshold must be positive")
    horizons = tuple(int(horizon) for horizon in forward_horizons)
    if not horizons or any(horizon < 1 for horizon in horizons):
        raise ValueError("forward_horizons must contain positive integers")

    df = data.copy().reset_index(drop=True)
    required = {"Open", "High", "Low", "Close", "Volume", regime_col}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("DataFrame is empty")
    if df[regime_col].isna().any():
        raise ValueError(f"{regime_col} contains NaN")
    if (df["Close"] <= 0).any():
        raise ValueError("Close must be positive")
    if (df["Volume"] < 0).any():
        raise ValueError("Volume must be non-negative")

    numeric_regimes = pd.to_numeric(df[regime_col], errors="raise")
    if not np.isfinite(numeric_regimes.to_numpy(dtype=float)).all():
        raise ValueError(f"{regime_col} must contain finite labels")
    if not np.allclose(numeric_regimes, np.rint(numeric_regimes)):
        raise ValueError(f"{regime_col} must contain integer-like labels")
    df[regime_col] = np.rint(numeric_regimes).astype(int)

    labels = [int(label) for label in sorted(df[regime_col].unique())]
    n = len(df)
    time_quality, timestamps = _time_quality(df, timestamp_col)

    df["_return_1"] = np.log(df["Close"] / df["Close"].shift(1))
    df["_abs_return_1"] = df["_return_1"].abs()
    df["_range"] = (df["High"] - df["Low"]) / df["Close"].shift(1)
    df["_log_volume"] = np.log1p(df["Volume"])

    counts = df[regime_col].value_counts().reindex(labels, fill_value=0)
    shares = counts / n
    share_values = shares.to_numpy(dtype=float)
    occupancy = {
        int(label): {
            "count": int(counts[label]),
            "share": float(shares[label]),
        }
        for label in labels
    }
    nonzero_shares = share_values[share_values > 0]
    entropy = float(-np.sum(nonzero_shares * np.log(nonzero_shares)))
    balance = {
        "min_share": float(share_values.min()),
        "max_share": float(share_values.max()),
        "entropy": entropy,
        "normalized_entropy": (
            float(entropy / np.log(len(labels))) if len(labels) > 1 else 0.0
        ),
        "effective_number_of_regimes": float(np.exp(entropy)),
        "herfindahl_index": float(np.square(share_values).sum()),
    }

    regimes = df[regime_col].to_numpy()
    change_points = np.flatnonzero(regimes[1:] != regimes[:-1]) + 1
    starts = np.r_[0, change_points]
    ends = np.r_[change_points, n]
    run_lengths = ends - starts
    run_labels = regimes[starts]
    duration_by_regime = {
        int(label): _duration_statistics(
            run_lengths[run_labels == label],
            short_run_threshold,
        )
        for label in labels
    }
    switch_rate = len(change_points) / (n - 1) if n > 1 else 0.0

    label_to_index = {label: index for index, label in enumerate(labels)}
    transition_counts = np.zeros((len(labels), len(labels)), dtype=int)
    for current, following in zip(regimes[:-1], regimes[1:]):
        transition_counts[
            label_to_index[int(current)],
            label_to_index[int(following)],
        ] += 1
    row_sums = transition_counts.sum(axis=1, keepdims=True)
    transition_probabilities = np.divide(
        transition_counts,
        row_sums,
        out=np.zeros_like(transition_counts, dtype=float),
        where=row_sums != 0,
    )
    transition_entropy = {}
    self_transition = {}
    for label, row_number in label_to_index.items():
        probabilities = transition_probabilities[row_number]
        nonzero = probabilities[probabilities > 0]
        raw_entropy = float(-np.sum(nonzero * np.log(nonzero)))
        transition_entropy[int(label)] = {
            "entropy": raw_entropy,
            "normalized_entropy": (
                float(raw_entropy / np.log(len(labels)))
                if len(labels) > 1
                else 0.0
            ),
        }
        self_transition[int(label)] = float(probabilities[row_number])

    market_columns = {
        "return_1": "_return_1",
        "absolute_return_1": "_abs_return_1",
        "range": "_range",
        "log_volume": "_log_volume",
    }
    market_stats = {}
    for label, group in df.groupby(regime_col, sort=True):
        market_stats[int(label)] = {
            public_name: _describe(group[column])
            for public_name, column in market_columns.items()
        }
        returns = group["_return_1"].dropna()
        market_stats[int(label)]["positive_return_fraction"] = (
            float((returns > 0).mean()) if len(returns) else None
        )

    current_tests = {
        public_name: {
            **_kruskal_by_regime(df, regime_col, column),
            "separation": _separation_by_regime(df, regime_col, column),
        }
        for public_name, column in market_columns.items()
    }

    forward_stats = {}
    squared_returns = df["_return_1"].pow(2)
    for horizon in horizons:
        return_col = f"_forward_return_{horizon}"
        volatility_col = f"_forward_volatility_{horizon}"
        df[return_col] = np.log(df["Close"].shift(-horizon) / df["Close"])
        df[volatility_col] = np.sqrt(
            squared_returns
            .shift(-horizon + 1)
            .rolling(horizon, min_periods=horizon)
            .sum()
        )

        by_regime = {}
        for label, group in df.groupby(regime_col, sort=True):
            forward_returns = group[return_col].dropna()
            by_regime[int(label)] = {
                "forward_return": _describe(forward_returns),
                "forward_volatility": _describe(group[volatility_col]),
                "positive_return_fraction": (
                    float((forward_returns > 0).mean())
                    if len(forward_returns)
                    else None
                ),
            }
        forward_stats[int(horizon)] = {
            "by_regime": by_regime,
            "return_test": _kruskal_by_regime(df, regime_col, return_col),
            "volatility_test": _kruskal_by_regime(
                df, regime_col, volatility_col
            ),
            "separation": {
                "forward_return": _separation_by_regime(
                    df, regime_col, return_col
                ),
                "forward_volatility": _separation_by_regime(
                    df, regime_col, volatility_col
                ),
            },
        }

    return {
        "general": {
            "n_observations": int(n),
            "n_regimes": int(len(labels)),
            "labels": labels,
        },
        "time_quality": time_quality,
        "occupancy": occupancy,
        "balance": balance,
        "persistence": {
            "switch_rate": float(switch_rate),
            "short_run_threshold": int(short_run_threshold),
            "overall_duration": _duration_statistics(
                run_lengths,
                short_run_threshold,
            ),
            "by_regime": duration_by_regime,
        },
        "transitions": {
            "label_order": labels,
            "count_matrix": transition_counts.tolist(),
            "probability_matrix": transition_probabilities.tolist(),
            "self_transition_probability": self_transition,
            "entropy_by_regime": transition_entropy,
        },
        "temporal_stability": _temporal_stability(
            regimes,
            labels,
            share_values,
            timestamps,
            temporal_blocks,
        ),
        "market_statistics": market_stats,
        "current_tests": current_tests,
        "forward_validation": forward_stats,
    }


def compare_regime_validations(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare two validation outputs using lightweight label-aligned drift."""
    reference_labels = [int(label) for label in reference["general"]["labels"]]
    candidate_labels = [int(label) for label in candidate["general"]["labels"]]
    labels = sorted(set(reference_labels).union(candidate_labels))

    def occupancy_vector(metrics: Mapping[str, Any]) -> np.ndarray:
        occupancy = metrics["occupancy"]
        return np.array(
            [
                float(_mapping_value(occupancy, label)["share"])
                if label in metrics["general"]["labels"]
                else 0.0
                for label in labels
            ]
        )

    reference_shares = occupancy_vector(reference)
    candidate_shares = occupancy_vector(candidate)
    midpoint = 0.5 * (reference_shares + candidate_shares)

    def kl_divergence(values: np.ndarray, target: np.ndarray) -> float:
        positive = values > 0
        return float(
            np.sum(values[positive] * np.log(values[positive] / target[positive]))
        )

    js_divergence = 0.5 * (
        kl_divergence(reference_shares, midpoint)
        + kl_divergence(candidate_shares, midpoint)
    )

    def aligned_transition_matrix(metrics: Mapping[str, Any]) -> np.ndarray:
        transitions = metrics["transitions"]
        order = [int(label) for label in transitions["label_order"]]
        source = np.asarray(transitions["probability_matrix"], dtype=float)
        result = np.zeros((len(labels), len(labels)), dtype=float)
        destination = {label: index for index, label in enumerate(labels)}
        for source_row, row_label in enumerate(order):
            for source_column, column_label in enumerate(order):
                result[
                    destination[row_label],
                    destination[column_label],
                ] = source[source_row, source_column]
        return result

    transition_difference = np.abs(
        aligned_transition_matrix(candidate)
        - aligned_transition_matrix(reference)
    )
    reference_median = float(
        reference["persistence"]["overall_duration"]["median"]
    )
    candidate_median = float(
        candidate["persistence"]["overall_duration"]["median"]
    )

    current_effect_differences = {
        metric: (
            candidate["current_tests"][metric]["epsilon_squared"]
            - reference["current_tests"][metric]["epsilon_squared"]
            if candidate["current_tests"][metric]["epsilon_squared"] is not None
            and reference["current_tests"][metric]["epsilon_squared"] is not None
            else None
        )
        for metric in reference["current_tests"]
    }
    forward_effect_differences = {}
    for horizon in reference["forward_validation"]:
        reference_horizon = _mapping_value(
            reference["forward_validation"], horizon
        )
        candidate_horizon = _mapping_value(
            candidate["forward_validation"], horizon
        )
        forward_effect_differences[int(horizon)] = {
            test_name: (
                candidate_horizon[test_name]["epsilon_squared"]
                - reference_horizon[test_name]["epsilon_squared"]
                if candidate_horizon[test_name]["epsilon_squared"] is not None
                and reference_horizon[test_name]["epsilon_squared"] is not None
                else None
            )
            for test_name in ("return_test", "volatility_test")
        }

    return {
        "labels_missing_in_candidate": sorted(
            set(reference_labels) - set(candidate_labels)
        ),
        "labels_unseen_in_reference": sorted(
            set(candidate_labels) - set(reference_labels)
        ),
        "occupancy": {
            "share_difference": {
                int(label): float(candidate_share - reference_share)
                for label, reference_share, candidate_share in zip(
                    labels, reference_shares, candidate_shares
                )
            },
            "total_variation_distance": float(
                0.5 * np.abs(candidate_shares - reference_shares).sum()
            ),
            "jensen_shannon_divergence": float(js_divergence),
            "normalized_jensen_shannon_divergence": float(
                js_divergence / np.log(2)
            ),
        },
        "persistence": {
            "switch_rate_difference": float(
                candidate["persistence"]["switch_rate"]
                - reference["persistence"]["switch_rate"]
            ),
            "median_duration_difference": float(
                candidate_median - reference_median
            ),
            "median_duration_ratio": (
                float(candidate_median / reference_median)
                if reference_median > 0
                else None
            ),
            "short_run_observation_share_difference": float(
                candidate["persistence"]["overall_duration"][
                    "observation_share_in_short_runs"
                ]
                - reference["persistence"]["overall_duration"][
                    "observation_share_in_short_runs"
                ]
            ),
        },
        "transition_probability_mean_absolute_difference": float(
            transition_difference.mean()
        ),
        "balance_normalized_entropy_difference": float(
            candidate["balance"]["normalized_entropy"]
            - reference["balance"]["normalized_entropy"]
        ),
        "temporal_stability_max_tv_difference": float(
            candidate["temporal_stability"][
                "max_occupancy_total_variation"
            ]
            - reference["temporal_stability"][
                "max_occupancy_total_variation"
            ]
        ),
        "current_effect_size_difference": current_effect_differences,
        "forward_effect_size_difference": forward_effect_differences,
    }
