"""Catch failures early: checks before a job moves the arm, and monitors while it moves."""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

from navbe import live, motion, paths, see
from navbe.robots import ACTIVE

# Tracking: 17 recorded runs of the real arm never lagged more than 26 degrees behind a command.
MAX_TRACKING_DEG = 30.0
TRACKING_TICKS = 6  # 0.2 s at 30 Hz
MAX_TEMP_C = 65  # STS3215 shuts itself down around 70
TEMP_EVERY = 30  # read temperature once a second, the bus is shared with the control loop
READ_FAILS = 5
CAMERA_FAILS = 3
SATURATED_TICKS = 30  # the policy asking for more than the speed limit for a whole second
MAX_Z = 3.0  # marker this many standard deviations from the training positions
CALIB_OLD_DAYS = 14

ARM = [name for name in ACTIVE.joints if name != "gripper"]

# What each panel job needs before it may start.
NEEDS: dict[str, tuple[str, ...]] = {
    "leader": ("leader",),
    "teleop": ("follower", "leader"),
    "teach": ("follower", "leader"),
    "mirror": ("follower", "leader"),
    "demo": ("follower", "leader", "camera", "calib"),
    "zero-pose": ("follower",),
    "hover": ("follower", "camera"),
    "touch-z": ("follower",),
    "vision": ("camera", "calib", "openrouter"),
    "monitor": ("follower", "camera", "calib", "openrouter"),
}


class Fault(RuntimeError):
    """Something is wrong enough that the arm must stop."""


class Monitor:
    """Watches one motion. Every method raises Fault when its limit is crossed.

    ponytail: stalls show up as tracking error; add servo current limits if a stall
    ever heats a motor without moving the error past the threshold.
    """

    def __init__(self) -> None:
        self.ticks = 0
        self._lagging = 0
        self._read_fails = 0
        self._camera_fails = 0
        self._saturated = 0

    def tick(self, robot: Any, command: dict[str, float], obs: dict | None) -> None:
        """Call once per control step with what was commanded and what the servos report."""
        self.ticks += 1
        if obs is None:
            self._read_fails += 1
            if self._read_fails >= READ_FAILS:
                raise Fault("se perdió la lectura de los servos (¿cable o alimentación?)")
            return
        self._read_fails = 0

        errors = {j: abs(float(command[f"{j}.pos"]) - float(obs[f"{j}.pos"])) for j in ARM}
        worst = max(errors, key=errors.__getitem__)
        self._lagging = self._lagging + 1 if errors[worst] > MAX_TRACKING_DEG else 0
        if self._lagging >= TRACKING_TICKS:
            raise Fault(f"el brazo no sigue la orden: {worst} a {errors[worst]:.0f}° (¿atascado o chocando?)")

        if self.ticks % TEMP_EVERY == 1:
            self._temperature(robot, errors[worst])

    def camera(self, ok: bool) -> None:
        """Report each camera read made during a motion."""
        self._camera_fails = 0 if ok else self._camera_fails + 1
        if self._camera_fails >= CAMERA_FAILS:
            raise Fault("la cámara dejó de responder")

    def saturation(self, clamped: bool) -> None:
        """Report whether the safety clamp had to cut the policy's command this step."""
        self._saturated = self._saturated + 1 if clamped else 0
        if self._saturated >= SATURATED_TICKS:
            raise Fault("la política pide movimientos bruscos de forma continua")

    def _temperature(self, robot: Any, error_deg: float) -> None:
        try:
            temps = robot.bus.sync_read("Present_Temperature", normalize=False)
        except Exception:  # a dead bus is caught by the position reads
            return
        hottest = max(temps, key=temps.__getitem__)
        live.publish({"health": {
            "fault": None, "hottest_joint": hottest, "temp_c": int(temps[hottest]),
            "tracking_error_deg": round(error_deg, 1),
        }})
        if temps[hottest] >= MAX_TEMP_C:
            raise Fault(f"servo {hottest} a {int(temps[hottest])} °C: apaga y deja enfriar")


def out_of_distribution(cond: np.ndarray, ckpt: dict[str, Any]) -> str | None:
    """Explain why the policy should not act on this marker position, or None if it may."""
    mean, std = np.asarray(ckpt["x_mean"])[:2], np.asarray(ckpt["x_std"])[:2]
    z = float(np.max(np.abs((np.asarray(cond)[:2] - mean) / std)))
    if z <= MAX_Z:
        return None
    return (
        f"el marcador está en ({cond[0]:.2f}, {cond[1]:.2f}) m, lejos de lo que la política "
        f"vio al entrenar ({z:.1f} desviaciones). Acércalo a la hoja."
    )


def preflight(job: str, mode: str = "ik") -> list[dict[str, Any]]:
    """Run the checks a job needs. A job may start when no blocking check fails."""
    needs = NEEDS.get(job, ())
    if job == "monitor" and mode == "policy":
        needs = (*needs, "policy")
    results = [_result(name, *CHECKS[name]()) for name in needs]
    if "calib" in needs and paths.CALIB.is_file():
        days = (time.time() - paths.CALIB.stat().st_mtime) / 86400
        detail = f"calibración de hace {days:.0f} días" + (
            ": repítela si moviste la cámara o la base" if days > CALIB_OLD_DAYS else ""
        )
        results.append(_result("calib_age", days <= CALIB_OLD_DAYS, detail, blocking=False))
    return results


def blockers(results: list[dict[str, Any]]) -> str:
    """The reasons a job cannot start, or an empty string."""
    return " · ".join(r["detail"] for r in results if r["blocking"] and not r["ok"])


def _result(name: str, ok: bool, detail: str, blocking: bool = True) -> dict[str, Any]:
    return {"name": name, "ok": ok, "detail": detail, "blocking": blocking}


def _port(role: str) -> tuple[bool, str]:
    from serial.tools import list_ports

    port = getattr(ACTIVE, role).port
    if port in [p.device for p in list_ports.comports()]:
        return True, f"{role} en {port}"
    return False, f"no está el puerto {port} ({role}): enchufa su USB"


def _camera() -> tuple[bool, str]:
    try:
        cam = see.open_cam()
        try:
            cam.read()
        finally:
            cam.disconnect()
    except Exception as exc:
        return False, f"la cámara no responde: {exc}"
    return True, "cámara lista"


def _calib() -> tuple[bool, str]:
    alignment = motion.sim_alignment()
    return alignment["ok"], "calibración correcta" if alignment["ok"] else "; ".join(alignment["issues"])


def _openrouter() -> tuple[bool, str]:
    see.load_env()
    ok = bool(os.environ.get("OPENROUTER_API_KEY"))
    return ok, "clave de OpenRouter lista" if ok else "falta la clave de OpenRouter en Ajustes"


def _policy() -> tuple[bool, str]:
    from navbe import policy

    try:
        policy.load_checkpoint()
    except Exception as exc:
        return False, str(exc)
    return True, "política compatible"


CHECKS = {
    "follower": lambda: _port("follower"),
    "leader": lambda: _port("leader"),
    "camera": _camera,
    "calib": _calib,
    "openrouter": _openrouter,
    "policy": _policy,
}
