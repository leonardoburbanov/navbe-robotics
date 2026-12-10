"""Server, jobs, health and settings."""

from __future__ import annotations

import os
import threading
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from navbe import health, jobs, motion, paths, see, teach
from navbe.api.common import stop_active

router = APIRouter()
shutdown = threading.Event()


class KeyBody(BaseModel):
    """OpenRouter key sent from the settings view."""

    key: str


@router.get("/jobs")
def current_job() -> dict[str, Any]:
    return jobs.current()


@router.get("/jobs/history")
def job_history() -> list[dict[str, Any]]:
    return jobs.history()


@router.post("/jobs/stop")
def stop_any_job() -> dict[str, Any]:
    return {"ok": True, "stopped": stop_active()}


@router.post("/shutdown")
def shutdown_server() -> dict[str, bool]:
    stop_active()
    shutdown.set()
    return {"ok": True}


@router.get("/health/preflight")
def preflight(job: str = "monitor", mode: str = "ik") -> dict[str, Any]:
    """Run a job's checks without starting it."""
    if job not in health.NEEDS:
        raise HTTPException(status_code=400, detail=f"tarea desconocida: {job}")
    if jobs.current()["status"] == "running":  # the checks would fight it for the camera
        raise HTTPException(status_code=409, detail="hay una tarea corriendo")
    checks = health.preflight(job, mode)
    return {"ok": not health.blockers(checks), "checks": checks}


@router.get("/settings")
def settings() -> dict[str, Any]:
    see.load_env()
    return {
        "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
        "model": see.MODEL,
        "signup_url": "https://openrouter.ai/",
    }


@router.get("/status")
def status() -> dict[str, Any]:
    """Report which setup artifacts exist on disk so the onboarding quest map reflects real progress."""
    see.load_env()
    return {
        "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
        "profile": paths.PROFILE.is_file(),
        "calib": paths.CALIB.is_file(),
        "tips": paths.TIPS.is_file(),
        "grasp": paths.GRASP_POSE.is_file(),
        "policy": paths.POLICY.is_file(),
        "sim_aligned": motion.sim_alignment(),
        "model": see.MODEL,
        "leader_port": teach.LEADER_PORT,
        "follower_port": teach.FOLLOWER_PORT,
    }


@router.put("/settings/openrouter")
def put_openrouter(body: KeyBody) -> dict[str, bool]:
    key = body.key.strip()
    if not key:
        raise HTTPException(status_code=400, detail="clave vacía")
    _write_env("OPENROUTER_API_KEY", key)
    os.environ["OPENROUTER_API_KEY"] = key
    return {"openrouter": True}


def _write_env(name: str, value: str) -> None:
    """Set one NAME=value line in .env and keep the other lines."""
    lines = paths.ENV.read_text(encoding="utf-8").splitlines() if paths.ENV.is_file() else []
    kept = [line for line in lines if not line.startswith(f"{name}=")]
    kept.append(f"{name}={value}")
    paths.ENV.write_text("\n".join(kept) + "\n", encoding="utf-8")
