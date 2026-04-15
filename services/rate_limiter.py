from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import config


def _today_key() -> str:
    return date.today().isoformat()


@dataclass
class QuotaState:
    day: str
    rpd_used: int
    minute_calls: list[float]

    @classmethod
    def load(cls, path: Path) -> QuotaState:
        if not path.exists():
            return cls(day=_today_key(), rpd_used=0, minute_calls=[])
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return cls(
                day=str(raw.get("day", _today_key())),
                rpd_used=int(raw.get("rpd_used", 0)),
                minute_calls=[float(x) for x in raw.get("minute_calls", [])],
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            return cls(day=_today_key(), rpd_used=0, minute_calls=[])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"day": self.day, "rpd_used": self.rpd_used, "minute_calls": self.minute_calls},
                indent=2,
            ),
            encoding="utf-8",
        )


class RateLimiter:
    """Global RPM (sliding 60s window) + RPD with persisted daily counter."""

    def __init__(
        self,
        rpm_limit: int | None = None,
        rpd_limit: int | None = None,
        state_path: Path | None = None,
    ) -> None:
        self.rpm_limit = rpm_limit if rpm_limit is not None else config.RPM_LIMIT
        self.rpd_limit = rpd_limit if rpd_limit is not None else config.RPD_LIMIT
        self.state_path = state_path or config.QUOTA_STATE_PATH
        self._lock = threading.Lock()

    def _rollover_day(self, st: QuotaState) -> QuotaState:
        today = _today_key()
        if st.day != today:
            return QuotaState(day=today, rpd_used=0, minute_calls=[])
        return st

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            st = QuotaState.load(self.state_path)
            st = self._rollover_day(st)
            now = time.monotonic()
            window_start = now - 60.0
            recent = [t for t in st.minute_calls if t > window_start]
            return {
                "day": st.day,
                "rpd_used": st.rpd_used,
                "rpd_limit": self.rpd_limit,
                "rpm_limit": self.rpm_limit,
                "calls_in_last_minute": len(recent),
            }

    def acquire(self, *, reason: str = "") -> dict[str, Any]:
        """Block until a slot is available. Returns meta for logging."""
        wait_rpm_s = 0.0
        while True:
            with self._lock:
                st = QuotaState.load(self.state_path)
                st = self._rollover_day(st)
                now_mono = time.monotonic()
                window_start = now_mono - 60.0
                st.minute_calls = [t for t in st.minute_calls if t > window_start]

                if st.rpd_used >= self.rpd_limit:
                    raise QuotaExceededError(
                        f"RPD limit reached ({st.rpd_used}/{self.rpd_limit})",
                        snapshot={
                            "day": st.day,
                            "rpd_used": st.rpd_used,
                            "rpd_limit": self.rpd_limit,
                        },
                    )

                if len(st.minute_calls) >= self.rpm_limit:
                    oldest = min(st.minute_calls)
                    sleep_for = max(0.01, oldest + 60.0 - now_mono)
                else:
                    st.minute_calls.append(now_mono)
                    st.save(self.state_path)
                    return {
                        "reason": reason,
                        "wait_rpm_s": round(wait_rpm_s, 3),
                        "rpd_used_after": st.rpd_used,
                    }

            time.sleep(sleep_for)
            wait_rpm_s += sleep_for

    def record_successful_request(self) -> dict[str, Any]:
        with self._lock:
            st = QuotaState.load(self.state_path)
            st = self._rollover_day(st)
            st.rpd_used += 1
            st.save(self.state_path)
            return {"rpd_used": st.rpd_used, "rpd_limit": self.rpd_limit, "day": st.day}


class QuotaExceededError(Exception):
    def __init__(self, message: str, snapshot: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.snapshot = snapshot or {}


_global_limiter = RateLimiter()


def get_limiter() -> RateLimiter:
    return _global_limiter
