"""Control panel API: one robot job at a time, started from the Vite viewer.

Run with `uv run python -m navbe.serve`. The same port also carries the live WebSocket
that watch.py publishes to, so the panel and the monitor share one process.
"""

from __future__ import annotations

import os
import subprocess
import threading
import time
import traceback
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from navbe import calibrate, dataset, live, motion, paths, policy, see, synth, table, teach, watch
from navbe.operator import Cancelled, Pick, WebOperator
from navbe.robots import ACTIVE

CALIB_KEYS = {"click", "s", "w", "undo", "enter", "quit"}
_lock = threading.Lock()
_job: dict[str, Any] = {"name": None, "status": "idle", "error": None}
_stop: threading.Event | None = None
_worker: threading.Thread | None = None
_shutdown = threading.Event()
_web = WebOperator(publish=live.publish)


class CalibEvent(BaseModel):
    """One click or key sent from the panel to the running calibration step."""

    kind: str
    x: float = 0.0
    y: float = 0.0


class KeyBody(BaseModel):
    """OpenRouter key sent from the settings view."""

    key: str


class MonitorBody(BaseModel):
    """Arena execution mode: classic IK planner or trained BC policy."""

    mode: str = "ik"


class PolicyTrainBody(BaseModel):
    """Dataset source for BC policy training."""

    source: str = "synth"


class TrialLabelBody(BaseModel):
    """User approval flag to include or exclude a real Arena trial in retraining."""

    approved: bool


class ProfileBody(BaseModel):
    """Live offset adjustments for aligning MuJoCo with the real follower."""

    joint_offsets_deg: dict[str, float]
    gripper_hold: float | None = None


def _start(name: str, target: Callable[[threading.Event], object]) -> dict[str, Any]:
    """Run one robot job in a thread. A second request gets 409 until the first ends."""
    global _stop, _worker
    with _lock:
        if _job["status"] == "running":
            raise HTTPException(status_code=409, detail=f"ocupado: {_job['name']}")
        stop = threading.Event()
        _stop = stop
        _job.update(name=name, status="running", error=None)
        snapshot = dict(_job)
    live.publish({"job": snapshot})
    worker = threading.Thread(target=_run, args=(name, target, stop), daemon=True)
    _worker = worker
    worker.start()
    return snapshot


def _finish(name: str) -> dict[str, bool]:
    """Ask the running job to stop between steps: teach saves its pose, monitor returns."""
    with _lock:
        if _job["name"] != name or _stop is None:
            raise HTTPException(status_code=409, detail=f"no corre {name}")
        _stop.set()
    return {"ok": True}


def stop_active() -> str | None:
    """Signal whatever robot job is currently running to stop cleanly (including calibration prompts)."""
    with _lock:
        name = _job["name"] if _job["status"] == "running" else None
        stop = _stop
    if stop is not None:
        stop.set()
    if name in ("zero-pose", "hover", "touch-z"):
        _web.push(Pick("quit", 0.0, 0.0))
    return name


def _run(name: str, target: Callable[[threading.Event], object], stop: threading.Event) -> None:
    """Worker thread: run the job, then release the robot lock and tell the panel."""
    error: str | None = None
    try:
        target(stop)
    except Cancelled as exc:
        error = f"cancelado: {exc}"
    except BaseException as exc:  # scripts end with SystemExit; keep the panel alive
        error = str(exc) or type(exc).__name__
        traceback.print_exc()
    finally:
        with _lock:
            _job.update(name=None, status="idle", error=error)
            done = dict(_job)
        live.publish({"job": done, "calib": None})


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


def _write_env(name: str, value: str) -> None:
    """Set one NAME=value line in .env and keep the other lines."""
    lines = paths.ENV.read_text(encoding="utf-8").splitlines() if paths.ENV.is_file() else []
    kept = [line for line in lines if not line.startswith(f"{name}=")]
    kept.append(f"{name}={value}")
    paths.ENV.write_text("\n".join(kept) + "\n", encoding="utf-8")


def _routes(app: FastAPI) -> None:
    """Register the panel routes on the FastAPI app that navbe.live serves."""

    @app.get("/jobs")
    def jobs() -> dict[str, Any]:
        return dict(_job)

    @app.post("/jobs/stop")
    def stop_any_job() -> dict[str, Any]:
        stopped = stop_active()
        return {"ok": True, "stopped": stopped}

    @app.post("/shutdown")
    def shutdown_server() -> dict[str, bool]:
        stop_active()
        _shutdown.set()
        return {"ok": True}

    @app.post("/jobs/leader")
    def leader() -> dict[str, Any]:
        return _start("leader", _open_leader_console)

    @app.post("/jobs/teleop")
    def teleop_start() -> dict[str, Any]:
        return _start("teleop", lambda stop: teach.teach(stop, save_pose=False))

    @app.post("/jobs/teleop/stop")
    def teleop_stop() -> dict[str, bool]:
        return _finish("teleop")

    @app.post("/jobs/teach")
    def teach_start() -> dict[str, Any]:
        return _start("teach", teach.teach)

    @app.post("/jobs/teach/save")
    def teach_save() -> dict[str, bool]:
        return _finish("teach")

    @app.post("/jobs/mirror/start")
    def mirror_start() -> dict[str, Any]:
        return _start("mirror", teach.mirror)

    @app.post("/jobs/mirror/stop")
    def mirror_stop() -> dict[str, bool]:
        return _finish("mirror")

    @app.get("/profile")
    def get_profile() -> dict[str, Any]:
        import json

        saved = json.loads(paths.PROFILE.read_text(encoding="utf-8")) if paths.PROFILE.is_file() else {}
        offsets = saved.get("joint_offsets_deg") or {}
        return {
            "joint_offsets_deg": {name: round(float(offsets.get(name, 0.0)), 3) for name in motion.JOINTS[:-1]},
            "gripper_hold": round(float(saved.get("gripper_hold", motion.GRIP_HOLD)), 2),
            "gripper_open": round(float(saved.get("gripper_open", motion.GRIP_OPEN)), 2),
            "sim_aligned": motion.sim_alignment(),
        }

    @app.put("/profile")
    def put_profile(body: ProfileBody) -> dict[str, Any]:
        import json

        saved = json.loads(paths.PROFILE.read_text(encoding="utf-8")) if paths.PROFILE.is_file() else {}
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

    @app.post("/jobs/zero-pose")
    def zero_pose() -> dict[str, Any]:
        return _start("zero-pose", lambda _stop: calibrate.calibrate_zero_pose(_web))

    @app.post("/jobs/hover")
    def hover() -> dict[str, Any]:
        return _start("hover", lambda _stop: calibrate.calibrate_hover(_web))

    @app.post("/jobs/touch-z")
    def touch_z() -> dict[str, Any]:
        return _start("touch-z", lambda _stop: calibrate.calibrate_touch_z(_web))

    @app.post("/jobs/vision")
    def vision() -> dict[str, Any]:
        return _start("vision", _vision)

    @app.post("/jobs/train")
    def train_start() -> dict[str, Any]:
        return _start("train", synth.run)

    @app.post("/jobs/train/stop")
    def train_stop() -> dict[str, bool]:
        return _finish("train")

    @app.get("/synth/summary")
    def synth_summary() -> dict[str, Any]:
        return synth.dataset_summary()

    @app.post("/jobs/demo/start")
    def demo_start() -> dict[str, Any]:
        return _start("demo", teach.record_demo)

    @app.post("/jobs/demo/stop")
    def demo_stop() -> dict[str, bool]:
        return _finish("demo")

    @app.post("/jobs/policy/train")
    def policy_train_start(body: PolicyTrainBody | None = None) -> dict[str, Any]:
        source = (body.source if body else "synth").strip()
        if source not in ("synth", "real", "hybrid"):
            raise HTTPException(status_code=400, detail=f"fuente desconocida: {source}")
        return _start("policy-train", lambda stop: policy.train(stop, source=source))

    @app.post("/jobs/policy/train/stop")
    def policy_train_stop() -> dict[str, bool]:
        return _finish("policy-train")

    @app.post("/jobs/policy/eval")
    def policy_eval_start() -> dict[str, Any]:
        return _start("policy-eval", policy.evaluate)

    @app.post("/jobs/policy/eval/stop")
    def policy_eval_stop() -> dict[str, bool]:
        return _finish("policy-eval")

    @app.post("/monitor/start")
    def monitor_start(body: MonitorBody | None = None) -> dict[str, Any]:
        mode = (body.mode if body else "ik").strip()
        if mode not in ("ik", "policy"):
            raise HTTPException(status_code=400, detail=f"modo desconocido: {mode}")
        if mode == "policy" and not paths.POLICY.is_file():
            raise HTTPException(status_code=400, detail="no hay política entrenada todavía")
        return _start("monitor", lambda stop: watch.main(stop, mode=mode))

    @app.post("/monitor/stop")
    def monitor_stop() -> dict[str, bool]:
        return _finish("monitor")

    @app.post("/trials/{trial_id}/label")
    def label_trial(trial_id: str, body: TrialLabelBody) -> dict[str, Any]:
        if "/" in trial_id or "\\" in trial_id or ".." in trial_id:
            raise HTTPException(status_code=400, detail="id de ensayo inválido")
        meta_path = paths.TRIALS / trial_id / "meta.json"
        if not meta_path.is_file():
            raise HTTPException(status_code=404, detail=f"ensayo no encontrado: {trial_id}")
        import json

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["approved"] = bool(body.approved)
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        dataset.set_approved(trial_id, bool(body.approved))
        return {"id": trial_id, "approved": bool(body.approved)}

    @app.post("/calib/event")
    def calib_event(body: CalibEvent) -> dict[str, bool]:
        if body.kind not in CALIB_KEYS:
            raise HTTPException(status_code=400, detail=f"accion desconocida: {body.kind}")
        _web.push(Pick(body.kind, body.x, body.y))
        return {"ok": True}

    @app.get("/settings")
    def settings() -> dict[str, Any]:
        see.load_env()
        return {
            "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
            "model": see.MODEL,
            "signup_url": "https://openrouter.ai/",
        }

    @app.get("/status")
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

    @app.put("/settings/openrouter")
    def put_openrouter(body: KeyBody) -> dict[str, bool]:
        key = body.key.strip()
        if not key:
            raise HTTPException(status_code=400, detail="clave vacía")
        _write_env("OPENROUTER_API_KEY", key)
        os.environ["OPENROUTER_API_KEY"] = key
        return {"openrouter": True}


def main() -> None:
    """Serve the panel API and the live socket on 127.0.0.1:8765 with clean Ctrl+C and /shutdown."""
    _shutdown.clear()
    live.start(configure=_routes)
    print("panel API lista en http://127.0.0.1:8765 · Ctrl+C para salir", flush=True)
    try:
        # Poll with short timeout so Windows delivers KeyboardInterrupt promptly.
        while not _shutdown.wait(0.3):
            pass
    except KeyboardInterrupt:
        print("\nCerrando consola...", flush=True)
    finally:
        stopped = stop_active()
        if stopped:
            print(f"Deteniendo proceso activo: {stopped}...", flush=True)
        if _worker is not None and _worker.is_alive():
            _worker.join(timeout=4.0)
        live.stop()
        print("Consola cerrada.", flush=True)


if __name__ == "__main__":
    main()
