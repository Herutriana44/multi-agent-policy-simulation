from __future__ import annotations

from flask import Flask, render_template

import config
from routes.api import bp as api_bp


def create_app() -> Flask:
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    app = Flask(
        __name__,
        template_folder="templates",
        static_folder="static",
    )
    app.register_blueprint(api_bp)

    @app.get("/")
    def index():
        return render_template("index.html")

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True, threaded=True)
