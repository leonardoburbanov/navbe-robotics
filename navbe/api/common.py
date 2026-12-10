"""What the route modules share: starting and stopping jobs."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException

from navbe import health, jobs, live
from navbe.operator import Pick, WebOperator

CALIB_JOBS = ("zero-pose", "hover", "touch-z")
web = WebOperator(publish=live.publish)


def start_job(name: str, target: Callable[[threading.Event], object], mode: str = "ik") -> dict[str, Any]:
    """Start a job if nothing else runs (409) and its preflight passes (412)."""
    running = jobs.current()
    if running["status"] == "running":
        raise HTTPException(status_code=409, detail=f"ocupado: {running['name']}")
    reason = health.blockers(health.preflight(name, mode))
    if reason:
        raise HTTPException(status_code=412, detail=reason)
    try:
        return jobs.start(name, target)
    except jobs.Busy as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def finish_job(name: str) -> dict[str, bool]:
    """Ask the named job to stop between steps: teach saves its pose, monitor returns."""
    if jobs.stop(name) is None:
        raise HTTPException(status_code=409, detail=f"no corre {name}")
    return {"ok": True}


def stop_active() -> str | None:
    """Stop whatever is running, including a calibration waiting for input."""
    name = jobs.stop()
    if name in CALIB_JOBS:
        web.push(Pick("quit", 0.0, 0.0))
    return name
