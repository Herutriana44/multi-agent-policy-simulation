from __future__ import annotations

import csv
import json
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import config


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class ResearchLogger:
    run_id: str
    run_dir: Path
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @classmethod
    def create(cls, base_dir: Path | None = None) -> ResearchLogger:
        base_dir = base_dir or config.RUNS_DIR
        base_dir.mkdir(parents=True, exist_ok=True)
        run_id = str(uuid.uuid4())
        run_dir = base_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return cls(run_id=run_id, run_dir=run_dir)

    @classmethod
    def for_existing(cls, run_id: str, base_dir: Path | None = None) -> ResearchLogger | None:
        base_dir = base_dir or config.RUNS_DIR
        run_dir = base_dir / run_id
        if not run_dir.is_dir():
            return None
        return cls(run_id=run_id, run_dir=run_dir)

    def path(self, name: str) -> Path:
        return self.run_dir / name

    def write_manifest(self, data: dict[str, Any]) -> None:
        data = {**data, "run_id": self.run_id, "updated_at": _utc_now_iso()}
        with self._lock:
            self.path("manifest.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def append_event(self, event_type: str, payload: dict[str, Any]) -> None:
        line = {
            "ts": _utc_now_iso(),
            "type": event_type,
            "payload": payload,
        }
        with self._lock:
            with self.path("events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def write_json(self, filename: str, data: Any) -> None:
        with self._lock:
            self.path(filename).write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    def append_runs_index(self, row: dict[str, Any]) -> None:
        config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        path = config.RUNS_INDEX_PATH
        fieldnames = [
            "run_id",
            "created_at",
            "policy_hash",
            "n_agents",
            "num_rounds",
            "mode",
            "status",
            "gemini_model",
        ]
        with self._lock:
            new_file = not path.exists()
            with path.open("a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                if new_file:
                    w.writeheader()
                w.writerow(row)
