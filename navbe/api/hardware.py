"""Everything that touches the arm or the camera."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from navbe import calibrate, dataset, live, motion, paths, see, table, teach, watch
from navbe.api.common import finish_job, start_job, web
from navbe.operator import Pick
from navbe.robots import ACTIVE

CALIB_KEYS = {"click", "s", "w", "undo", "enter", "quit"}
router = APIRouter()


class CalibEvent(BaseModel):
    """One click or key sent from the panel to the running calibration step."""

    kind: str
    x: float = 0.0
    y: float = 0.0


class MonitorBody(BaseModel):
    """Arena execution mode: classic IK planner or trained BC policy."""

    mode: str = "ik"


class TrialLabelBody(BaseModel):
    """User approval flag to include or exclude a real Arena trial in retraining."""

    approved: bool


class ProfileBody(BaseModel):
    """Live offset adjustments for aligning MuJoCo with the real follower."""

    joint_offsets_deg: dict[str, float]
    gripper_hold: float | None = None


@router.post("/jobs/leader")
def leader() -> dict[str, Any]:
    return start_job("leader", _open_leader_console)


@router.post("/jobs/teleop")
def teleop_start() -> dict[str, Any]:
    return start_job("teleop", lambda stop: teach.teach(stop, save_pose=False))


@router.post("/jobs/teleop/stop")
def teleop_stop() -> dict[str, bool]:
    return finish_job("teleop")


@router.post("/jobs/teach")
def teach_start() -> dict[str, Any]:
    return start_job("teach", teach.teach)


@router.post("/jobs/teach/save")
def teach_save() -> dict[str, bool]:
    return finish_job("teach")


@router.post("/jobs/mirror/start")
def mirror_start() -> dict[str, Any]:
    return start_job("mirror", teach.mirror)


@router.post("/jobs/mirror/stop")
def mirror_stop() -> dict[str, bool]:
    return finish_job("mirror")


@router.post("/jobs/demo/start")
def demo_start() -> dict[str, Any]:
    return start_job("demo", teach.record_demo)


@router.post("/jobs/demo/stop")
def demo_stop() -> dict[str, bool]:
    return finish_job("demo")


@router.post("/jobs/zero-pose")
def zero_pose() -> dict[str, Any]:
    return start_job("zero-pose", lambda _stop: calibrate.calibrate_zero_pose(web))


@router.post("/jobs/hover")
def hover() -> dict[str, Any]:
    return start_job("hover", lambda _stop: calibrate.calibrate_hover(web))


@router.post("/jobs/touch-z")
def touch_z() -> dict[str, Any]:
    return start_job("touch-z", lambda _stop: calibrate.calibrate_touch_z(web))


@router.post("/calib/event")
def calib_event(body: CalibEvent) -> dict[str, bool]:
    if body.kind not in CALIB_KEYS:
        raise HTTPException(status_code=400, detail=f"accion desconocida: {body.kind}")
    web.push(Pick(body.kind, body.x, body.y))
    return {"ok": True}


@router.post("/jobs/vision")
def vision() -> dict[str, Any]:
    return start_job("vision", _vision)


@router.post("/monitor/start")
def monitor_start(body: MonitorBody | None = None) -> dict[str, Any]:
    mode = (body.mode if body else "ik").strip()
    if mode not in ("ik", "policy"):
        raise HTTPException(status_code=400, detail=f"modo desconocido: {mode}")
    return start_job("monitor", lambda stop: watch.main(stop, mode=mode), mode=mode)


@router.post("/monitor/stop")
def monitor_stop() -> dict[str, bool]:
    return finish_job("monitor")


@router.post("/trials/{trial_id}/label")
def label_trial(trial_id: str, body: TrialLabelBody) -> dict[str, Any]:
    if "/" in trial_id or "\\" in trial_id or ".." in trial_id:
        raise HTTPException(status_code=400, detail="id de ensayo inválido")
    meta_path = paths.TRIALS / trial_id / "meta.json"
    if not meta_path.is_file():
        raise HTTPException(status_code=404, detail=f"ensayo no encontrado: {trial_id}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["approved"] = bool(body.approved)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    dataset.set_approved(trial_id, bool(body.approved))
    return {"id": trial_id, "approved": bool(body.approved)}


@router.get("/profile")
def get_profile() -> dict[str, Any]:
    saved = _saved_profile()
    offsets = saved.get("joint_offsets_deg") or {}
    return {
        "joint_offsets_deg": {name: round(float(offsets.get(name, 0.0)), 3) for name in motion.JOINTS[:-1]},
        "gripper_hold": round(float(saved.get("gripper_hold", motion.GRIP_HOLD)), 2),
        "gripper_open": round(float(saved.get("gripper_open", motion.GRIP_OPEN)), 2),
        "sim_aligned": motion.sim_alignment(),
    }


@router.put("/profile")
def put_profile(body: ProfileBody) -> dict[str, Any]:
    saved = _saved_profile()
    offsets = saved.get("joint_offsets_deg") or {}
    for name in motion.JOINTS[:-1]:
        if name in body.joint_offsets_deg:
            offsets[name] = round(float(body.joint_offsets_deg[name]), 3)
    saved["joint_offsets_deg"] = offsets
    if body.gripper_hold is not None:
        saved["gripper_hold"] = round(max(4.0, min(95.0, float(body.gripper_hold))), 2)
    paths.PROFILE.parent.mkdir(parents=True, exist_ok=True)
    paths.PROFILE.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    return {
        "joint_offsets_deg": offsets,
        "gripper_hold": saved.get("gripper_hold", motion.GRIP_HOLD),
        "sim_aligned": motion.sim_alignment(),
    }


def _saved_profile() -> dict[str, Any]:
    return json.loads(paths.PROFILE.read_text(encoding="utf-8")) if paths.PROFILE.is_file() else {}


def _open_leader_console(stop: threading.Event) -> None:
    """Run the official LeRobot leader calibration in its own console and wait for it to end."""
    command = [
        "uv",
        "run",
        "lerobot-calibrate",
        f"--teleop.type={ACTIVE.id}_leader",
        f"--teleop.port={teach.LEADER_PORT}",
        f"--teleop.id={teach.LEADER_ID}",
    ]
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    process = subprocess.Popen(command, cwd=paths.ROOT, creationflags=flags)
    while process.poll() is None and not stop.is_set():
        time.sleep(0.5)
    if process.poll() is None:
        process.terminate()


def _vision(stop: threading.Event) -> None:
    """Take one photo, check the marker against the sheet, and ask the model for its sentence."""
    see.load_env()
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise RuntimeError("falta la clave de OpenRouter en Ajustes")
    model, data = motion.load()
    cam = see.open_cam()
    try:
        frame = see.latest_frame(cam)
    finally:
        cam.disconnect()
    layout = table.put_calibrated(model, data, frame)
    inside = table.covered(model, data)
    vision: dict[str, Any] = {
        "inside": inside,
        "model": see.MODEL,
        "photo_jpeg": see.jpeg_b64(layout["drawn"]),
        "choice": None,
        "map": None,
    }
    if not inside:
        context = see.pose_text(model, data)
        vision["map"] = context
        vision["choice"] = see.decide(see.jpeg_b64(frame), context)
    live.publish({"vision": vision})
