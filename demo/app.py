"""Small local Flask application for the presentation demo.

The app only serves precomputed presentation assets.  It never imports or runs
an experiment implementation, so opening the demo cannot retrain a model or
modify immutable research artifacts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from flask import Flask, jsonify, render_template


DEMO_ROOT = Path(__file__).resolve().parent
GENERATED = DEMO_ROOT / "static" / "generated"


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "assets_ready": (GENERATED / "demo_data.json").exists()}

    @app.get("/api/demo-data")
    def demo_data():
        asset = GENERATED / "demo_data.json"
        if not asset.exists():
            return jsonify(
                {
                    "error": "Presentation assets are missing. Run: "
                    "conda run -n btc-regimes-detector python demo/build_assets.py"
                }
            ), 503
        return app.response_class(asset.read_text(encoding="utf-8"), mimetype="application/json")

    return app


app = create_app()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the local BTC Regimes Detector presentation demo")
    parser.add_argument("--port", type=int, default=8000, help="Local loopback port (default: 8000)")
    args = parser.parse_args()
    app.run(host="127.0.0.1", port=args.port, debug=False)
