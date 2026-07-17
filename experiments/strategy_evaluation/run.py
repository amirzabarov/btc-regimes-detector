from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ONE_WAY_COST = 0.0
PERIODS_PER_YEAR = 365.25 * 24 * 4
STRATEGIES = {
    "ema_32_96": {"gate": {1, 3}, "kind": "ema"},
    "bollinger_96_2": {"gate": {0, 1}, "kind": "bollinger"},
    "donchian_96": {"gate": {1, 3}, "kind": "donchian"},
}


def _stateful(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """Long/cash rule where entry wins if entry and exit coincide."""
    position = np.zeros(len(entry), dtype=np.int8)
    held = False
    for i, (enter, leave) in enumerate(zip(entry, exit_, strict=True)):
        if bool(enter):
            held = True
        elif bool(leave):
            held = False
        position[i] = held
    return pd.Series(position, index=entry.index, name="signal_position")


def build_signal(frame: pd.DataFrame, kind: str) -> pd.Series:
    close = frame["Close"].astype(float)
    if kind == "ema":
        return (close.ewm(span=32, adjust=False).mean() > close.ewm(span=96, adjust=False).mean()).astype("int8")
    if kind == "bollinger":
        middle = close.rolling(96, min_periods=96).mean()
        lower = middle - 2.0 * close.rolling(96, min_periods=96).std(ddof=0)
        return _stateful(close <= lower, close >= middle)
    if kind == "donchian":
        upper = frame["High"].astype(float).rolling(96, min_periods=96).max().shift(1)
        lower = frame["Low"].astype(float).rolling(96, min_periods=96).min().shift(1)
        return _stateful(close > upper, close < lower)
    raise ValueError(f"Unknown strategy kind: {kind}")


def evaluate_variant(
    frame: pd.DataFrame,
    signal_position: pd.Series,
    allowed_regimes: set[int] | None,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    result = frame.loc[:, ["Open time", "Close", "regime"]].copy()
    result["signal_position"] = signal_position.astype("int8")
    gate = pd.Series(True, index=result.index) if allowed_regimes is None else result["regime"].isin(allowed_regimes)
    result["regime_gate"] = gate.astype("int8")
    result["target_position"] = (result["signal_position"] & result["regime_gate"]).astype("int8")
    # Every target is known at this candle's close; the held position begins next candle.
    result["position"] = result["target_position"].shift(1, fill_value=0).astype("int8")
    result["asset_return"] = result["Close"].pct_change().fillna(0.0)
    result["turnover"] = result["position"].diff().abs().fillna(result["position"]).astype("int8")
    result["cost"] = result["turnover"] * ONE_WAY_COST
    result["gross_return"] = result["position"] * result["asset_return"]
    result["net_return"] = result["gross_return"] - result["cost"]
    result["equity"] = (1.0 + result["net_return"]).cumprod()
    result["drawdown"] = result["equity"] / result["equity"].cummax() - 1.0

    total_return = float(result["equity"].iloc[-1] - 1.0)
    years = len(result) / PERIODS_PER_YEAR
    annualized_log_return = np.log(result["equity"].iloc[-1]) / years
    annualized_return = (
        float(np.expm1(annualized_log_return))
        if annualized_log_return < np.log(np.finfo(float).max)
        else float("inf")
    )
    annualized_volatility = float(result["net_return"].std(ddof=0) * np.sqrt(PERIODS_PER_YEAR))
    sharpe = float(annualized_return / annualized_volatility) if annualized_volatility else np.nan
    metrics = {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "sharpe": sharpe,
        "max_drawdown": float(result["drawdown"].min()),
        "exposure": float(result["position"].mean()),
        "one_way_turnover": int(result["turnover"].sum()),
        "trade_count": int((result["turnover"] > 0).sum()),
    }
    return result, metrics


def _daily(equity: pd.DataFrame) -> pd.DataFrame:
    data = equity.copy()
    data.index = pd.to_datetime(data["Open time"], errors="raise")
    return data.resample("1D").agg(
        net_return=("net_return", lambda x: float((1.0 + x).prod() - 1.0)),
        gross_return=("gross_return", lambda x: float((1.0 + x).prod() - 1.0)),
        cost=("cost", "sum"),
        turnover=("turnover", "sum"),
        exposure=("position", "mean"),
        equity=("equity", "last"),
    )


def _charts(metrics: pd.DataFrame, curves: dict[str, pd.DataFrame], output: Path, split: str) -> None:
    figure, axis = plt.subplots(figsize=(12, 5))
    for name, frame in curves.items():
        axis.plot(pd.to_datetime(frame["Open time"]), frame["equity"], label=name)
    axis.set(title=f"{split.title()} equity curves (zero transaction costs)", ylabel="Equity", xlabel="Date")
    axis.legend(ncol=2, fontsize=8)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "equity_curves.png", dpi=150)
    plt.close(figure)


def evaluate_cross_map_donchian(
    maps: list[tuple[str, Path, set[int]]], output: Path
) -> pd.DataFrame:
    """Evaluate one declared Donchian gate per validation map, without selection."""
    for _, source, _ in maps:
        _resolve_split(source, include_test=False)
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, object]] = []
    curves: dict[str, pd.DataFrame] = {}
    sources: list[dict[str, object]] = []
    for label, source, gate in maps:
        frame = pd.read_parquet(source)
        required = {"Open time", "Close", "High", "Low", "regime"}
        missing = required.difference(frame.columns)
        if missing or len(frame) == 0 or not frame.index.is_unique:
            raise ValueError(f"Invalid validation map {source}: missing={sorted(missing)}")
        signal = build_signal(frame, "donchian")
        safe_label = label.replace("/", "_")
        for suffix, allowed in (("baseline", None), ("declared_gate", gate)):
            variant = f"{label}__{suffix}"
            equity, metrics = evaluate_variant(frame, signal, allowed)
            equity.to_parquet(output / f"equity_{safe_label}__{suffix}.parquet", index=True)
            rows.append({"map": label, "variant": suffix, "regime_gate": "none" if allowed is None else "/".join(map(str, sorted(allowed))), **metrics})
            curves[variant] = equity
        sources.append({"label": label, "source": str(source), "declared_gate": sorted(gate)})
    table = pd.DataFrame(rows)
    table.to_csv(output / "metrics.csv", index=False, float_format="%.8f")
    table.to_parquet(output / "metrics.parquet", index=False)
    figure, axis = plt.subplots(figsize=(12, 5))
    for name, frame in curves.items():
        axis.plot(pd.to_datetime(frame["Open time"]), frame["equity"], label=name)
    axis.set(title="Validation Donchian(96) equity curves (zero transaction costs)", ylabel="Equity", xlabel="Date")
    axis.legend(ncol=2, fontsize=8)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "equity_curves.png", dpi=150)
    plt.close(figure)
    view = table.assign(name=table["map"] + "__" + table["variant"]).set_index("name")
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, column, title in zip(axes, ["total_return", "sharpe", "max_drawdown"], ["Total return", "Sharpe", "Max drawdown"], strict=True):
        axis.bar(view.index, view[column])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=60, labelsize=7)
        axis.axhline(0, color="black", linewidth=0.7)
    figure.tight_layout()
    figure.savefig(output / "comparison.png", dpi=150)
    plt.close(figure)
    report = [
        "# Cross-map validation-only Donchian(96) audit",
        "",
        "This is a fixed, descriptive validation comparison of existing causal maps. It is not a new selection, optimisation, or substitute for the consumed final test holdout.",
        "",
        "## Metrics",
        "",
        table.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Fixed assumptions",
        "",
        "- Long/cash Donchian(96); each declared regime gate is applied only to its named map.",
        "- Signals known at candle close are shifted one candle; transaction costs are zero.",
        "- Only `regimes_validation.parquet` inputs were read. No test map, test metric, map alteration, or gate optimisation was performed.",
    ]
    (output / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({"split": "validation", "strategy": "donchian_96", "cost_per_one_way_turnover": ONE_WAY_COST, "maps": sources}, indent=2) + "\n", encoding="utf-8")
    return table

    view = metrics.set_index("variant")
    figure, axes = plt.subplots(1, 3, figsize=(13, 4))
    for axis, column, title in zip(axes, ["annualized_return", "sharpe", "max_drawdown"], ["Annualized return", "Sharpe", "Max drawdown"], strict=True):
        axis.bar(view.index, view[column], color=["#4c78a8" if x.endswith("baseline") else "#f58518" for x in view.index])
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=60, labelsize=7)
        axis.axhline(0, color="black", linewidth=0.7)
    figure.tight_layout()
    figure.savefig(output / "comparison.png", dpi=150)
    plt.close(figure)


def _resolve_split(source: Path, include_test: bool) -> str:
    if source.name == "regimes_validation.parquet":
        return "validation"
    if source.name == "regimes_test.parquet":
        if not include_test:
            raise ValueError("Test evaluation requires the explicit --include-test flag")
        return "test"
    raise ValueError("Strategy evaluation accepts only regimes_validation.parquet or regimes_test.parquet")


def run(
    source: Path,
    output: Path,
    *,
    include_test: bool = False,
    validation_reference: Path | None = None,
) -> pd.DataFrame:
    split = _resolve_split(source, include_test)
    if split == "test" and validation_reference is None:
        raise ValueError("Test evaluation requires --validation-reference for its fixed descriptive comparison")
    if split == "validation" and validation_reference is not None:
        raise ValueError("--validation-reference is only valid with --include-test")
    frame = pd.read_parquet(source)
    required = {"Open time", "Close", "High", "Low", "regime"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{split.title()} map missing columns: {sorted(missing)}")
    if len(frame) == 0 or not frame.index.is_unique:
        raise ValueError(f"{split.title()} map must be nonempty with a unique index")
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, object]] = []
    curves: dict[str, pd.DataFrame] = {}
    strategy_names = ("donchian_96",) if split == "test" else tuple(STRATEGIES)
    for strategy in strategy_names:
        spec = STRATEGIES[strategy]
        signal = build_signal(frame, str(spec["kind"]))
        for suffix, gate in (("baseline", None), ("regime_gated", set(spec["gate"]))):
            variant = f"{strategy}__{suffix}"
            equity, metrics = evaluate_variant(frame, signal, gate)
            equity.to_parquet(output / f"equity_{variant}.parquet", index=True)
            _daily(equity).to_parquet(output / f"daily_{variant}.parquet", index=True)
            rows.append({"variant": variant, "strategy": strategy, "regime_gate": "none" if gate is None else "/".join(map(str, sorted(gate))), **metrics})
            curves[variant] = equity
    table = pd.DataFrame(rows)
    table.to_csv(output / "metrics.csv", index=False, float_format="%.8f")
    table.to_parquet(output / "metrics.parquet", index=False)
    _charts(table, curves, output, split)
    assumptions = [
        (
            "Validation-only input: state_scorecard/h002/regimes_validation.parquet; no train or test map is read."
            if split == "validation"
            else "Final holdout input: state_scorecard/h002/regimes_test.parquet, accessed only through the explicit --include-test flag; it is not a tuning source."
        ),
        "Signals use candle-close information; target positions are shifted one candle before returns.",
        "Transaction costs, financing, spread, slippage, market impact and execution constraints are excluded: this is a signal-only comparison.",
        "Parameters and gates are fixed by the directive; no post-result tuning or selection is performed.",
    ]
    comparison: pd.DataFrame | None = None
    if validation_reference is not None:
        validation_metrics = pd.read_parquet(validation_reference)
        variants = table["variant"].tolist()
        fixed_validation = validation_metrics.loc[validation_metrics["variant"].isin(variants)].copy()
        if fixed_validation["variant"].tolist() != variants:
            raise ValueError("Validation reference does not contain the required fixed Donchian variants")
        comparison_columns = ["total_return", "annualized_return", "sharpe", "max_drawdown", "exposure"]
        comparison = table.loc[:, ["variant", *comparison_columns]].merge(
            fixed_validation.loc[:, ["variant", *comparison_columns]],
            on="variant",
            suffixes=("_test", "_validation"),
            validate="one_to_one",
        )
        for column in comparison_columns:
            comparison[f"{column}_difference"] = comparison[f"{column}_test"] - comparison[f"{column}_validation"]
    lines = [f"# {split.title()} strategy evaluation — state_scorecard/h002", "", "## Metrics", "", table.to_markdown(index=False, floatfmt=".4f")]
    if comparison is not None:
        lines.extend(["", "## Fixed validation comparison", "", "This final-holdout comparison is descriptive only and is not used for tuning, selection, or any new configuration.", "", comparison.to_markdown(index=False, floatfmt=".4f")])
    lines.extend(["", "## Assumptions and limitations", ""])
    lines.extend(f"- {item}" for item in assumptions)
    lines.extend(["", "## Artifacts", "", "- `equity_*.parquet`: candle-level shifted positions, turnover, returns and equity.", "- `daily_*.parquet`: daily compounded returns, turnover, exposure and closing equity.", f"- `equity_curves.png` and `comparison.png`: {split}-only charts."])
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest_strategies = {
        name: {**spec, "gate": sorted(spec["gate"])}
        for name, spec in STRATEGIES.items()
        if name in strategy_names
    }
    (output / "manifest.json").write_text(json.dumps({"source": str(source), "split": split, "include_test": include_test, "validation_reference": None if validation_reference is None else str(validation_reference), "cost_per_one_way_turnover": ONE_WAY_COST, "strategies": manifest_strategies, "variants": table["variant"].tolist()}, indent=2) + "\n", encoding="utf-8")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fixed long/cash strategies on a regime map")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-test", action="store_true", help="Permit the single final-holdout Donchian evaluation on regimes_test.parquet")
    parser.add_argument("--validation-reference", type=Path, help="Fixed validation metrics.parquet for a descriptive test-only comparison")
    parser.add_argument(
        "--cross-map",
        action="append",
        metavar="LABEL=VALIDATION_PATH|LABELS",
        help="Repeat for a validation-only fixed Donchian audit, e.g. baseline=.../regimes_validation.parquet|1",
    )
    args = parser.parse_args()
    if args.cross_map:
        if args.source or args.include_test or args.validation_reference:
            parser.error("--cross-map cannot be combined with single-map or test options")
        maps = []
        for item in args.cross_map:
            try:
                label, payload = item.split("=", 1)
                path_text, labels_text = payload.rsplit("|", 1)
                labels = {int(value) for value in labels_text.split(",") if value}
            except ValueError as error:
                parser.error(f"Invalid --cross-map value {item!r}: {error}")
            if not label or not labels:
                parser.error("Each --cross-map entry needs a label and at least one regime label")
            maps.append((label, Path(path_text), labels))
        metrics = evaluate_cross_map_donchian(maps, args.output)
        print(metrics.to_string(index=False))
        return
    if args.source is None:
        parser.error("--source is required unless --cross-map is used")
    metrics = run(args.source, args.output, include_test=args.include_test, validation_reference=args.validation_reference)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
