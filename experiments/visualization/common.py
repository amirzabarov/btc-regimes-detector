from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from core.config import RAW_COLUMN_NAMES


COMMON_PLOTS = {"timeline", "occupancy", "transitions", "forward"}


def _save_figure(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _paint_regime_background(
    axis: plt.Axes,
    timestamps: pd.Series,
    close: pd.Series,
    regimes: pd.Series,
) -> None:
    """Paint each candle's published regime as a faint vertical bar."""
    dates = mdates.date2num(pd.to_datetime(timestamps).to_numpy())
    width = float(np.median(np.diff(dates))) * 1.05 if len(dates) > 1 else 1.0
    low = float(close.min())
    high = float(close.max())
    padding = max((high - low) * 0.04, 1.0)
    low -= padding
    height = high - low + 2 * padding
    colors = [plt.get_cmap("tab10")(int(label) % 10) for label in regimes]
    axis.bar(
        timestamps,
        np.full(len(close), height),
        bottom=low,
        width=width,
        color=colors,
        alpha=0.18,
        linewidth=0,
        align="center",
        zorder=0,
    )
    axis.set_ylim(low, low + height)


def render_timeline(
    frame: pd.DataFrame,
    split: str,
    output_dir: Path,
    max_points: int,
) -> Path:
    step = max(1, int(np.ceil(len(frame) / max_points)))
    sampled = frame.iloc[::step]
    timestamps = pd.to_datetime(
        sampled[RAW_COLUMN_NAMES["open_time"]],
        errors="raise",
    )

    figure, axis = plt.subplots(figsize=(14, 5))
    close = sampled[RAW_COLUMN_NAMES["close"]]
    _paint_regime_background(axis, timestamps, close, sampled["regime"])
    axis.plot(timestamps, close, color="0.2", linewidth=0.8, zorder=2)
    axis.set_title(f"BTC close and regimes — {split}")
    axis.set_xlabel("Time")
    axis.set_ylabel("Close")
    output = output_dir / f"timeline_{split}.png"
    _save_figure(figure, output)
    return output


def render_timeline_segments(
    frame: pd.DataFrame,
    split: str,
    output_dir: Path,
    segments: int = 4,
) -> Path:
    """Render readable consecutive windows instead of compressing a full split."""
    timestamps = pd.to_datetime(
        frame[RAW_COLUMN_NAMES["open_time"]],
        errors="raise",
    )
    bounds = np.linspace(0, len(frame), segments + 1, dtype=int)
    figure, axes = plt.subplots(
        segments,
        1,
        figsize=(14, 2.8 * segments),
        sharey=False,
    )
    axes = np.atleast_1d(axes)
    for position, axis in enumerate(axes):
        start, end = bounds[position], bounds[position + 1]
        window = frame.iloc[start:end]
        window_time = timestamps.iloc[start:end]
        close = window[RAW_COLUMN_NAMES["close"]]
        _paint_regime_background(axis, window_time, close, window["regime"])
        axis.plot(window_time, close, color="0.2", linewidth=0.8, zorder=2)
        axis.set_title(
            f"{window_time.iloc[0]:%Y-%m-%d} — {window_time.iloc[-1]:%Y-%m-%d}",
            loc="left",
            fontsize=10,
        )
        axis.set_ylabel("Close")
        axis.grid(axis="y", color="0.9", linewidth=0.6)
    axes[-1].set_xlabel("Time")
    output = output_dir / f"timeline_segments_{split}.png"
    _save_figure(figure, output)
    return output


def render_occupancy(
    metrics: dict[str, Any],
    split: str,
    output_dir: Path,
) -> Path:
    occupancy = metrics["occupancy"]
    labels = sorted(occupancy, key=int)
    shares = [occupancy[label]["share"] for label in labels]

    figure, axis = plt.subplots(figsize=(8, 4))
    axis.bar([str(label) for label in labels], shares, color="tab:blue")
    axis.set_ylim(0, max(shares) * 1.15)
    axis.set_title(f"Regime occupancy — {split}")
    axis.set_xlabel("Regime")
    axis.set_ylabel("Share")
    output = output_dir / f"occupancy_{split}.png"
    _save_figure(figure, output)
    return output


def render_transitions(
    metrics: dict[str, Any],
    split: str,
    output_dir: Path,
) -> Path:
    transitions = metrics["transitions"]
    labels = transitions["label_order"]
    matrix = np.asarray(transitions["probability_matrix"], dtype=float)

    figure, axis = plt.subplots(figsize=(6, 5))
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                f"{matrix[row, column]:.2f}",
                ha="center",
                va="center",
                color="black",
            )
    axis.set_xticks(range(len(labels)), labels=labels)
    axis.set_yticks(range(len(labels)), labels=labels)
    axis.set_xlabel("Next regime")
    axis.set_ylabel("Current regime")
    axis.set_title(f"Transition probabilities — {split}")
    figure.colorbar(image, ax=axis)
    output = output_dir / f"transitions_{split}.png"
    _save_figure(figure, output)
    return output


def render_forward_means(
    metrics: dict[str, Any],
    split: str,
    output_dir: Path,
) -> Path:
    forward = metrics["forward_validation"]
    horizons = sorted(forward, key=int)
    labels = sorted(
        next(iter(forward.values()))["by_regime"],
        key=int,
    )
    x = np.arange(len(horizons), dtype=float)
    width = 0.8 / max(1, len(labels))

    figure, axis = plt.subplots(figsize=(10, 5))
    for position, label in enumerate(labels):
        means = [
            forward[horizon]["by_regime"][label]["forward_return"]["mean"]
            for horizon in horizons
        ]
        means = [np.nan if value is None else value for value in means]
        axis.bar(
            x + position * width,
            means,
            width=width,
            label=f"regime {label}",
        )
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(
        x + width * (len(labels) - 1) / 2,
        labels=[str(horizon) for horizon in horizons],
    )
    axis.set_xlabel("Forward horizon")
    axis.set_ylabel("Mean log return")
    axis.set_title(f"Forward returns by regime — {split}")
    axis.legend()
    output = output_dir / f"forward_returns_{split}.png"
    _save_figure(figure, output)
    return output


def render_common(
    regimes: dict[str, pd.DataFrame],
    validation: dict[str, Any],
    output_dir: Path,
    plots: set[str],
    splits: list[str],
    max_points: int,
) -> list[Path]:
    unknown = plots.difference(COMMON_PLOTS)
    if unknown:
        raise ValueError(f"Unknown common plots: {sorted(unknown)}")

    generated = []
    for split in splits:
        if "timeline" in plots:
            generated.append(
                render_timeline(regimes[split], split, output_dir, max_points)
            )
            generated.append(
                render_timeline_segments(regimes[split], split, output_dir)
            )
        if "occupancy" in plots:
            generated.append(render_occupancy(validation[split], split, output_dir))
        if "transitions" in plots:
            generated.append(
                render_transitions(validation[split], split, output_dir)
            )
        if "forward" in plots:
            generated.append(
                render_forward_means(validation[split], split, output_dir)
            )
    return generated
