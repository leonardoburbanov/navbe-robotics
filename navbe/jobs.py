"""One robot job at a time, each with an id and a line in the history."""

from __future__ import annotations

import json
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from typing import Any

from navbe import live, paths
from navbe.operator import Cancelled

IDLE: dict[str, Any] = {"id": None, "name": None, "status": "idle", "error": None}

_lock = threading.Lock()
_job = dict(IDLE)
_stop: threading.Event | None = None
_worker: threading.Thread | None = None


class Busy(RuntimeError):
    """Another job is running."""


def current() -> dict[str, Any]:
    with _lock:
        return dict(_job)


def start(name: str, target: Callable[[threading.Event], object]) -> dict[str, Any]:
    """Run target(stop_event) in a thread. Raises Busy while another job runs."""
    global _stop, _worker
    with _lock:
        if _job["status"] == "running":
            raise Busy(f"ocupado: {_job['name']}")
        _stop = threading.Event()
        _job.update(id=uuid.uuid4().hex[:8], name=name, status="running", error=None)
        snapshot = dict(_job)
        _worker = threading.Thread(target=_run, args=(snapshot["id"], name, target, _stop), daemon=True)
    live.publish({"job": snapshot})
    _worker.start()
    return snapshot


def stop(name: str | None = None) -> str | None:
    """Ask the running job (only if called `name`, when given) to stop. Returns its name."""
    with _lock:
        if _job["status"] != "running" or (name is not None and _job["name"] != name):
            return None
        _stop.set()
        return _job["name"]


def wait(timeout: float) -> None:
    """Wait for the last job's thread to end."""
    if _worker is not None:
        _worker.join(timeout)


def history(limit: int = 50) -> list[dict[str, Any]]:
    """Finished jobs, newest first."""
    if not paths.JOBS.is_file():
        return []
    lines = paths.JOBS.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in reversed(lines[-limit:])]


def _run(job_id: str, name: str, target: Callable, stop_event: threading.Event) -> None:
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    t0 = time.monotonic()
    error: str | None = None
    outcome = "ok"
    try:
        target(stop_event)
    except Cancelled as exc:
        error, outcome = f"cancelado: {exc}", "cancelled"
    except BaseException as exc:  # scripts end with SystemExit; keep the panel alive
        error, outcome = str(exc) or type(exc).__name__, "failed"
        traceback.print_exc()
    finally:
        record = {
            "id": job_id, "name": name, "started": started,
            "seconds": round(time.monotonic() - t0, 1), "status": outcome, "error": error,
        }
        paths.JOBS.parent.mkdir(parents=True, exist_ok=True)
        with paths.JOBS.open("a", encoding="utf-8") as log:
            log.write(json.dumps(record, ensure_ascii=False) + "\n")
        with _lock:
            _job.update(IDLE, error=error)
            done = dict(_job)
        live.publish({"job": done, "calib": None})
