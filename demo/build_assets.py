"""Build read-only presentation assets from saved experiment artifacts.

This is deliberately a presentation pipeline, not an experiment runner.  It
reads the saved `regimes_validation.parquet` maps and validation/strategy
reports, aggregates them for the browser, and writes only below
`demo/static/generated/`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

# Keep Matplotlib's cache inside the writable presentation layer on restricted
# local environments.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mpl-cache"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parent / ".numba-cache"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from umap import UMAP


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "static" / "generated"

REGIME_COLORS = {
    "0": "#5b8ff9",
    "1": "#a78bfa",
    "2": "#f2b84b",
    "3": "#e77891",
    "-1": "#858aa0",
}

METHODS: dict[str, dict[str, Any]] = {
    "baseline_h008": {
        "title": "Manual baseline",
        "artifact": "Data/experiments/baseline/h008",
        "principle": "Rules over trend, returns and volatility.",
        "features": "basic_features: returns, volatility, moving-average distance, volume, drawdown",
        "strength": "Transparent control map with balanced, named states.",
        "issue": "Rules are hand-designed; they do not discover new geometry.",
        "status": "useful",
        "labels": {"0": "sideways / neutral", "1": "trend up", "2": "trend down", "3": "high volatility"},
        "colors": {"0": "#7f8ea3", "1": "#35b779", "2": "#e76f51", "3": "#f2b84b"},
    },
    "state_scorecard_h002": {
        "title": "State scorecard",
        "artifact": "Data/experiments/state_scorecard/h002",
        "principle": "Scores trend and turbulence, then confirms a state for three candles.",
        "features": "trend, realized movement, range and volume-flow signals",
        "strength": "Most readable and persistent four-state map.",
        "issue": "A clean map still does not prove predictive trading alpha.",
        "status": "useful",
        "labels": {
            "0": "trend down · calm",
            "1": "trend up · calm",
            "2": "trend down · turbulent",
            "3": "trend up · turbulent",
        },
        "colors": {"0": "#d65f5f", "1": "#35b779", "2": "#f2a541", "3": "#147d64"},
    },
    "causal_hmm_confirmation_h001": {
        "title": "HMM + confirmation",
        "artifact": "Data/experiments/causal_hmm_confirmation/h001",
        "principle": "Hidden-state filter uses information available at the current candle, then confirms a change.",
        "features": "trend and flow representation",
        "strength": "Avoids the look-ahead of a full-sequence Viterbi decode.",
        "issue": "State labels remain latent rather than naturally human-readable.",
        "status": "limited",
        "labels": {"0": "latent state 0", "1": "latent state 1", "2": "latent state 2", "3": "latent state 3"},
    },
    "kmeans_h002": {
        "title": "KMeans",
        "artifact": "Data/experiments/kmeans/h002",
        "principle": "Partitions local feature vectors around Euclidean centroids.",
        "features": "standardized feature vectors",
        "strength": "Simple, fast geometric baseline.",
        "issue": "One cluster dominates; local vectors overlap strongly.",
        "status": "rejected",
        "labels": {"0": "cluster 0", "1": "cluster 1", "2": "cluster 2", "3": "cluster 3"},
    },
    "gmm_h001": {
        "title": "Gaussian mixture model",
        "artifact": "Data/experiments/gmm/h001",
        "principle": "Soft Gaussian components assign each local feature vector.",
        "features": "standardized feature vectors",
        "strength": "Can represent elliptical, partly overlapping groups.",
        "issue": "Rare components and weak separation remain.",
        "status": "limited",
        "labels": {},
    },
    "dbscan_h001": {
        "title": "DBSCAN",
        "artifact": "Data/experiments/dbscan/h001",
        "principle": "Finds dense regions and treats isolated vectors as noise.",
        "features": "standardized feature vectors",
        "strength": "Does not force a fixed number of clusters.",
        "issue": "Density is uneven: a dominant cluster plus fragmented rare labels.",
        "status": "rejected",
        "labels": {},
    },
}

EXTRA_METHODS = [
    {
        "title": "BIRCH",
        "principle": "Builds a compact tree of local feature summaries.",
        "features": "standardized feature vectors",
        "strength": "Memory-friendly clustering baseline.",
        "issue": "Collapsed into one dominant group on this feature geometry.",
        "status": "rejected",
    },
    {
        "title": "HMM (Viterbi)",
        "principle": "Decodes the most likely hidden-state path across the full sequence.",
        "features": "trend and flow representation",
        "strength": "Useful diagnostic for latent temporal structure.",
        "issue": "Full-sequence decoding sees future observations; not an honest online map.",
        "status": "diagnostic only",
    },
]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _metric_summary(validation: dict[str, Any]) -> dict[str, float | None]:
    split = validation["validation"]
    shares = [row["share"] for row in split["occupancy"].values()]
    persistence = split["persistence"]
    forward = split["forward_validation"].get("96", {})
    drift = validation.get("train_vs_validation", {})
    return {
        "min_occupancy": min(shares) if shares else None,
        "entropy": split["balance"].get("normalized_entropy"),
        "switch_rate": persistence.get("switch_rate"),
        "median_duration": persistence.get("overall_duration", {}).get("median"),
        "short_run_share": persistence.get("overall_duration", {}).get("observation_share_in_short_runs"),
        "drift_tv": drift.get("occupancy", {}).get("total_variation_distance"),
        "forward_return_effect": forward.get("return_test", {}).get("epsilon_squared"),
        "forward_volatility_effect": forward.get("volatility_test", {}).get("epsilon_squared"),
    }


def _serialise_window(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Compress 15-minute candles to 4-hour OHLC bars for a responsive browser."""
    grouped = (
        frame.set_index("timestamp")
        .resample("4h")
        .agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "regime": "last"})
        .dropna(subset=["Open", "High", "Low", "Close"])
        .reset_index()
    )
    return [
        {
            "t": row.timestamp.isoformat(),
            "o": round(float(row.Open), 2),
            "h": round(float(row.High), 2),
            "l": round(float(row.Low), 2),
            "c": round(float(row.Close), 2),
            "r": str(int(row.regime)),
        }
        for row in grouped.itertuples(index=False)
    ]


def _method_asset(method_id: str, spec: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    artifact = ROOT / spec["artifact"]
    frame = pd.read_parquet(artifact / "regimes_validation.parquet")
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["Open time"].astype(str).str.strip(), errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    validation = _read_json(artifact / "validation.json")
    labels = spec["labels"] or {str(label): f"cluster/state {label}" for label in sorted(frame["regime"].unique())}
    colors = {label: spec.get("colors", {}).get(label, REGIME_COLORS.get(label, "#a78bfa")) for label in labels}
    windows = {
        "Full validation (2024)": frame,
        "Q1 — breakout and reversal": frame.loc[(frame.timestamp >= "2024-01-01") & (frame.timestamp < "2024-04-01")],
        "Q2 — trend transition": frame.loc[(frame.timestamp >= "2024-04-01") & (frame.timestamp < "2024-07-01")],
        "Q3 — range and turbulence": frame.loc[(frame.timestamp >= "2024-07-01") & (frame.timestamp < "2024-10-01")],
        "Q4 — year-end movement": frame.loc[(frame.timestamp >= "2024-10-01") & (frame.timestamp < "2025-01-01")],
    }
    payload = {
        "id": method_id,
        "title": spec["title"],
        "status": spec["status"],
        "principle": spec["principle"],
        "features": spec["features"],
        "strength": spec["strength"],
        "issue": spec["issue"],
        "labels": labels,
        "colors": colors,
        "metrics": _metric_summary(validation),
        "windows": {name: _serialise_window(part) for name, part in windows.items() if not part.empty},
    }
    return payload, frame


def _build_umap_embeddings(frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Fit presentation-only UMAP views over selectable fixed feature spaces."""
    dataset = pd.read_parquet(ROOT / "Data/datasets/dataset_15m.parquet")
    basic_features = [
        "return_1", "return_16", "return_96", "volatility_16", "volatility_96",
        "range", "ma_distance_32", "ma_distance_96", "volume_zscore_96", "drawdown_96",
    ]
    trend_features = [
        "momentum_4", "momentum_32", "momentum_192", "volatility_32", "volatility_192",
        "ma_distance_48", "ma_distance_192", "drawdown_192",
    ]
    market_structure_features = [
        "intrabar_return", "relative_range", "upper_wick", "lower_wick", "volume_zscore_192",
        "trades_zscore_192", "taker_buy_volume_zscore_192", "quote_volume_zscore_192",
    ]
    feature_sets = [
        {
            "id": "basic",
            "title": "Basic market features",
            "description": "10 returns, volatility, moving-average, volume and drawdown features.",
            "features": basic_features,
        },
        {
            "id": "trend",
            "title": "Trend features",
            "description": "8 momentum, trend-distance, volatility and drawdown features; a compact trend-regime feature family.",
            "features": trend_features,
        },
        {
            "id": "trend_structure",
            "title": "Trend + market structure",
            "description": "16 trend and candle-structure features; scorecard labels use the momentum_192 and relative_range axes from this space.",
            "features": [*trend_features, *market_structure_features],
        },
    ]
    methods = ("kmeans_h002", "state_scorecard_h002", "causal_hmm_confirmation_h001")
    labels = pd.concat(
        [frames[method_id][["regime"]].rename(columns={"regime": method_id}) for method_id in methods],
        axis=1,
        join="inner",
    )
    all_features = [feature for spec in feature_sets for feature in spec["features"]]
    all_features = list(dict.fromkeys(all_features))
    joined = dataset[all_features].join(labels, how="inner").dropna()
    sampled = joined.sample(n=min(3600, len(joined)), random_state=42).sort_index()
    for spec in feature_sets:
        matrix = StandardScaler().fit_transform(sampled[spec["features"]])
        coordinates = UMAP(
            n_components=2,
            n_neighbors=30,
            min_dist=0.15,
            metric="euclidean",
            random_state=42,
        ).fit_transform(matrix)
        spec["points"] = [
            {
                "x": round(float(x), 4),
                "y": round(float(y), 4),
                "labels": {method_id: str(int(sampled.iloc[index][method_id])) for method_id in methods},
            }
            for index, (x, y) in enumerate(coordinates)
        ]
    return {
        "sample_size": len(sampled),
        "umap_parameters": {"n_neighbors": 30, "min_dist": 0.15, "metric": "euclidean", "random_state": 42},
        "feature_sets": feature_sets,
    }


def _plot_validation(methods: dict[str, dict[str, Any]]) -> None:
    ids = ["baseline_h008", "state_scorecard_h002", "causal_hmm_confirmation_h001", "kmeans_h002", "gmm_h001", "dbscan_h001"]
    labels = [methods[item]["title"] for item in ids]
    entropy = [methods[item]["metrics"]["entropy"] or 0 for item in ids]
    occupancy = [methods[item]["metrics"]["min_occupancy"] or 0 for item in ids]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained", facecolor="#121722")
    axes[0].barh(labels, entropy, color="#5b8ff9")
    axes[0].set_title("Validation balance")
    axes[0].set_xlabel("Normalized entropy")
    axes[0].set_xlim(0, 1)
    axes[1].barh(labels, occupancy, color="#57c5b6")
    axes[1].set_title("Smallest regime share")
    axes[1].set_xlabel("Validation occupancy")
    axes[1].set_xlim(0, max(0.1, max(occupancy) * 1.15))
    for axis in axes:
        axis.set_facecolor("#151b27")
        axis.grid(axis="x", color="#5b6575", alpha=0.25)
        axis.tick_params(colors="#dce5f2")
        axis.title.set_color("#edf1f8")
        axis.xaxis.label.set_color("#b9c4d3")
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#526071")
    fig.savefig(OUT / "validation_comparison.png", dpi=160, facecolor="#121722")
    plt.close(fig)


def _plot_trading() -> list[dict[str, Any]]:
    validation = pd.read_csv(ROOT / "Data/experiments/strategy_evaluation/state_scorecard_h002_validation_zero_cost/metrics.csv")
    holdout = pd.read_csv(ROOT / "Data/experiments/strategy_evaluation/state_scorecard_h002_test_holdout/metrics.csv")
    rows = []
    for scope, frame in (("validation", validation), ("final holdout", holdout)):
        subset = frame.loc[frame["strategy"] == "donchian_96"]
        for row in subset.itertuples(index=False):
            rows.append(
                {
                    "scope": scope,
                    "variant": "regime-gated" if "gated" in row.variant else "baseline",
                    "return": float(row.total_return),
                    "sharpe": float(row.sharpe),
                    "max_drawdown": float(row.max_drawdown),
                }
            )
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), layout="constrained", facecolor="#121722")
    palette = ["#858aa0", "#57c5b6"]

    def style(axis: plt.Axes, title: str, ylabel: str) -> None:
        axis.set_facecolor("#151b27")
        axis.axhline(0, color="#d0d4df", linewidth=0.8)
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(axis="y", color="#5b6575", alpha=0.25)
        axis.tick_params(colors="#dce5f2")
        axis.title.set_color("#edf1f8")
        axis.yaxis.label.set_color("#b9c4d3")
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#526071")

    strategies = ["ema_32_96", "bollinger_96_2", "donchian_96"]
    labels = ["EMA 32/96", "Bollinger", "Donchian"]
    x = np.arange(len(strategies))
    width = 0.36
    for axis, column, title, ylabel, multiplier in (
        (axes[0], "total_return", "Validation: total return", "Total return, %", 100),
        (axes[1], "sharpe", "Validation: Sharpe ratio", "Sharpe ratio", 1),
        (axes[2], "max_drawdown", "Validation: maximum drawdown", "Drawdown magnitude, %", -100),
    ):
        baseline = validation.set_index("strategy").loc[strategies]
        axis.bar(x - width / 2, baseline.loc[baseline["variant"].str.endswith("baseline"), column].to_numpy() * multiplier, width, label="without regimes", color=palette[0])
        gated = baseline.loc[baseline["variant"].str.endswith("gated")]
        axis.bar(x + width / 2, gated[column].to_numpy() * multiplier, width, label="with regimes", color=palette[1])
        axis.set_xticks(x, labels)
        style(axis, title, ylabel)
        axis.legend(frameon=False, labelcolor="#dce5f2", fontsize=8)
    fig.savefig(OUT / "trading_audit.png", dpi=160, facecolor="#121722")
    plt.close(fig)
    return rows


def _build_audit_context() -> dict[str, Any]:
    """Describe the fixed validation-to-holdout comparison without new backtests."""
    result: dict[str, Any] = {}
    for split, filename in (("validation", "regimes_validation.parquet"), ("holdout", "regimes_test.parquet")):
        frame = pd.read_parquet(ROOT / "Data/experiments/state_scorecard/h002" / filename)
        result[split] = {
            "start": str(frame["Open time"].iloc[0]).strip(),
            "end": str(frame["Open time"].iloc[-1]).strip(),
            "rows": int(len(frame)),
            "market_return": float(frame["Close"].iloc[-1] / frame["Close"].iloc[0] - 1.0),
            "occupancy": {str(key): float(value) for key, value in frame["regime"].value_counts(normalize=True).sort_index().items()},
        }
    return result


def _build_validation_strategy_summary() -> list[dict[str, Any]]:
    """Expose the already-saved multi-strategy validation diagnostic."""
    frame = pd.read_csv(
        ROOT / "Data/experiments/strategy_evaluation/state_scorecard_h002_validation_zero_cost/metrics.csv"
    )
    return [
        {
            "strategy": str(row.strategy),
            "variant": "regime-gated" if "gated" in str(row.variant) else "baseline",
            "gate": str(row.regime_gate),
            "return": float(row.total_return),
            "sharpe": float(row.sharpe),
            "max_drawdown": float(row.max_drawdown),
            "exposure": float(row.exposure),
        }
        for row in frame.itertuples(index=False)
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    methods: dict[str, dict[str, Any]] = {}
    raw_frames: dict[str, pd.DataFrame] = {}
    for method_id, spec in METHODS.items():
        methods[method_id], raw_frames[method_id] = _method_asset(method_id, spec)
    umap = _build_umap_embeddings(raw_frames)
    _plot_validation(methods)
    trading = _plot_trading()
    payload = {
        "generated_from": "saved immutable experiment artifacts; no experiment model was retrained or rerun",
        "regime_colors": REGIME_COLORS,
        "methods": methods,
        "extra_methods": EXTRA_METHODS,
        "umap": umap,
        "trading": trading,
        "audit_context": _build_audit_context(),
        "strategy_validation": _build_validation_strategy_summary(),
    }
    (OUT / "demo_data.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {OUT / 'demo_data.json'} and static charts.")


if __name__ == "__main__":
    main()
