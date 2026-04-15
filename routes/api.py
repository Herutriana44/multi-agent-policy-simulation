from __future__ import annotations

import json
import queue
import threading
import time
import zipfile
from io import BytesIO
from flask import Blueprint, Response, jsonify, request, send_file

import config
from agents.simulation import run_pipeline
from analysis.metrics import estimate_requests
from research.research_logger import ResearchLogger

bp = Blueprint("api", __name__, url_prefix="/api")

_run_queues: dict[str, queue.Queue] = {}
_run_lock = threading.Lock()


def _sse_format(obj: dict) -> str:
    return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"


@bp.post("/runs")
def start_run():
    body = request.get_json(force=True, silent=True) or {}
    logger = ResearchLogger.create()
    run_id = logger.run_id

    q: queue.Queue = queue.Queue()
    with _run_lock:
        _run_queues[run_id] = q

    def emit(ev: dict) -> None:
        q.put(ev)

    def worker() -> None:
        try:
            run_pipeline(logger, body, emit=emit)
        finally:
            q.put({"type": "_end"})

        def cleanup() -> None:
            time.sleep(180)
            with _run_lock:
                _run_queues.pop(run_id, None)

        threading.Thread(target=cleanup, daemon=True).start()

    threading.Thread(target=worker, daemon=True, name=f"run-{run_id}").start()
    return jsonify({"run_id": run_id, "stream_url": f"/api/runs/{run_id}/stream"})


@bp.get("/runs/<run_id>/stream")
def stream_run(run_id: str):
    def gen():
        with _run_lock:
            q = _run_queues.get(run_id)
        if q is None:
            yield _sse_format(
                {
                    "type": "error",
                    "error": "Unknown or completed run; start a new run and connect quickly",
                }
            )
            return
        while True:
            try:
                item = q.get(timeout=600)
            except queue.Empty:
                yield _sse_format({"type": "error", "error": "stream timeout"})
                break
            if item.get("type") == "_end":
                break
            yield _sse_format(item)

    return Response(
        gen(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@bp.get("/runs/<run_id>/export.zip")
def export_run(run_id: str):
    base = config.RUNS_DIR / run_id
    if not base.is_dir():
        return jsonify({"error": "not found"}), 404
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in base.rglob("*"):
            if p.is_file():
                arc = p.relative_to(base)
                zf.write(p, arcname=str(arc))
    buf.seek(0)
    return send_file(
        buf,
        mimetype="application/zip",
        as_attachment=True,
        download_name=f"run_{run_id}.zip",
    )


@bp.get("/runs/<run_id>/files/<path:name>")
def get_run_file(run_id: str, name: str):
    path = (config.RUNS_DIR / run_id / name).resolve()
    base = (config.RUNS_DIR / run_id).resolve()
    if not str(path).startswith(str(base)) or not path.is_file():
        return jsonify({"error": "not found"}), 404
    return send_file(path)


@bp.get("/estimate")
def estimate():
    n_agents = int(request.args.get("n_agents", 5))
    num_rounds = int(request.args.get("num_rounds", 2))
    mode = request.args.get("mode", "batch")
    sentiment_units = n_agents + n_agents * num_rounds
    est = estimate_requests(
        n_agents,
        num_rounds,
        mode,
        sentiment_units=sentiment_units,
        sentiment_batch_size=config.SENTIMENT_BATCH_SIZE,
    )
    return jsonify(est)


@bp.get("/quota")
def quota():
    from services.rate_limiter import get_limiter

    return jsonify(get_limiter().snapshot())
