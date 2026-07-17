# BTC Regimes Detector — local demo

This is a standalone presentation layer for the course demo. It reads saved,
immutable artifacts from `Data/experiments/` and creates browser-ready assets
under `demo/static/generated/`. It does **not** train models, rerun hypotheses,
change DVC, or rewrite research artifacts.

## Run

First create or refresh the derived presentation assets:

```bash
conda run -n btc-regimes-detector python demo/build_assets.py
```

Then run the local Flask server:

```bash
conda run -n btc-regimes-detector python demo/app.py
```

Open `http://127.0.0.1:8000`.

If that port is unavailable, choose another local-only port, for example:

```bash
conda run -n btc-regimes-detector python demo/app.py --port 8765
```

## What is generated

- `demo_data.json`: aggregated 4-hour validation candles with their **saved**
  regime labels, validation summaries, three feature-space UMAP projections and
  the saved strategy-audit metrics;
- `validation_comparison.png` and `trading_audit.png`: static supporting
  figures for the narrative.

The UMAP views are presentation-only projections of existing features.
They do not refit any clustering or regime model; only the visual embedding is
rebuilt from fixed saved validation vectors.

## Quick presentation path (5–7 minutes)

1. State the question and the honest result in the opening screen.
2. Walk through cleaning, features and common validation.
3. Compare the readable scorecard map with the collapsed KMeans map.
4. Use the UMAP section to explain why local feature clustering overlaps.
5. Separate map quality from forward statistics and trading usefulness.
6. Show Donchian validation versus final holdout and the negative replication.
7. Close with uncertainty-aware, walk-forward future work.

This is an educational ML demo, not investment advice.
