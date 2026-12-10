"""Leader teleop: copy joints to the follower and save a grasp pose when told to stop."""

from __future__ import annotations

import json
import threading
import time

try:
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

import cv2
import numpy as np

from so101 import live, motion, park, paths, see, table

LEADER_PORT = "COM3"
LEADER_ID = "my_awesome_leader_arm"
FOLLOWER_PORT = "COM4"
FOLLOWER_ID = "follower"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DT = 1.0 / 30.0


def teach(stop: threading.Event, save_pose: bool = True) -> dict[str, float]:
    """Mirror the leader onto the follower until stop is set, publishing live joints and camera.

    When save_pose is True, also save the final pose to data/grasp_pose.json and
    update gripper_hold in data/robot_profile.json.
    """
    park.require_serial(LEADER_PORT, FOLLOWER_PORT)
    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id=LEADER_ID))
    follower = SO101Follower(
        SO101FollowerConfig(port=FOLLOWER_PORT, id=FOLLOWER_ID, disable_torque_on_disconnect=False)
    )
    leader.connect()
    follower.connect()
    cam = _open_cam()
    live.publish({"stage": "teleop", "photo_jpeg": None, "message": "teleoperando con el líder"})
    tick = 0
    try:
        action = leader.get_action()
        while not stop.is_set():
            action = leader.get_action()
            follower.send_action(action)
            event: dict = {
                "stage": "teleop",
                "joints": {k: float(v) for k, v in action.items()},
                "message": "teleoperando con el líder",
            }
            tick += 1
            if cam is not None and tick % 3 == 0:
                photo = _cam_jpeg(cam)
                if photo is not None:
                    event["photo_jpeg"] = photo
            live.publish(event)
            time.sleep(DT)
        pose = {name: float(action[f"{name}.pos"]) for name in JOINTS}
        if save_pose:
            paths.GRASP_POSE.parent.mkdir(parents=True, exist_ok=True)
            paths.GRASP_POSE.write_text(json.dumps(pose, indent=2), encoding="utf-8")
            profile = json.loads(paths.PROFILE.read_text(encoding="utf-8")) if paths.PROFILE.is_file() else {}
            profile["gripper_hold"] = round(max(4.0, float(pose["gripper"])), 2)
            profile.setdefault("gripper_open", 65.0)
            paths.PROFILE.write_text(json.dumps(profile, indent=2), encoding="utf-8")
            print(json.dumps(pose, indent=2))
            print(f"Guardado en {paths.GRASP_POSE} y {paths.PROFILE}")
        return pose
    finally:
        if cam is not None:
            cam.disconnect()
        if follower.is_connected:
            follower.disconnect()
        if leader.is_connected:
            leader.disconnect()


def record_demo(stop: threading.Event) -> dict:
    """Record a full leader-follower demonstration into data/demos/<timestamp>/ for BC training."""
    park.require_serial(LEADER_PORT, FOLLOWER_PORT)
    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id=LEADER_ID))
    follower = SO101Follower(
        SO101FollowerConfig(port=FOLLOWER_PORT, id=FOLLOWER_ID, disable_torque_on_disconnect=False)
    )
    leader.connect()
    follower.connect()
    cam = see.open_cam()
    model, data = motion.load()
    names = [f"{name}.pos" for name in JOINTS]
    obs_rows: list[list[float]] = []
    act_rows: list[list[float]] = []
    try:
        start_bgr = see.latest_frame(cam)
        layout = table.put_calibrated(model, data, start_bgr)
        marker_pose = {
            "x": round(float(layout["marker_xy"][0]), 4),
            "y": round(float(layout["marker_xy"][1]), 4),
            "yaw_deg": round(float(layout["yaw_deg"]), 1),
        }
        live.publish(
            {
                "stage": "teleop",
                "photo_jpeg": see.jpeg_b64(layout["drawn"]),
                "message": "grabando demostración real con el líder",
            }
        )
        tick = 0
        while not stop.is_set():
            started = time.perf_counter()
            obs = follower.get_observation()
            action = leader.get_action()
            follower.send_action(action)
            obs_rows.append([float(obs[n]) for n in names])
            act_rows.append([float(action[n]) for n in names])
            tick += 1
            event: dict = {
                "stage": "teleop",
                "joints": {k: float(v) for k, v in action.items()},
                "message": f"grabando demo real · {tick} frames",
            }
            if tick % 3 == 0:
                photo = _cam_jpeg(cam)
                if photo is not None:
                    event["photo_jpeg"] = photo
            live.publish(event)
            delay = DT - (time.perf_counter() - started)
            if delay > 0:
                time.sleep(delay)

        after_bgr = see.latest_frame(cam)
        covered = False
        try:
            table.put_calibrated(model, data, after_bgr)
            covered = bool(table.covered(model, data))
        except Exception:
            covered = False

        folder = paths.DEMOS / time.strftime("%Y%m%d-%H%M%S")
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / "frame.jpg"), layout["drawn"])
        cv2.imwrite(str(folder / "after.jpg"), after_bgr)
        np.savez_compressed(
            folder / "joints.npz",
            names=np.array(names),
            obs=np.asarray(obs_rows, dtype=np.float32),
            actions=np.asarray(act_rows, dtype=np.float32),
        )
        meta = {
            "source": "leader-demo",
            "marker_pose": marker_pose,
            "n_frames": len(act_rows),
            "seconds": round(len(act_rows) * DT, 1),
            "covered": covered,
            "approved": covered,
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        live.publish(
            {
                "stage": "idle",
                "message": f"demo guardada ({len(act_rows)} frames, {'dentro' if covered else 'fuera'})",
            }
        )
        return meta
    finally:
        cam.disconnect()
        if follower.is_connected:
            follower.disconnect()
        if leader.is_connected:
            leader.disconnect()


def mirror(stop: threading.Event) -> None:
    """Teleop with the leader while streaming live camera, MuJoCo render, and leader/follower deltas."""
    park.require_serial(LEADER_PORT, FOLLOWER_PORT)
    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id=LEADER_ID))
    follower = SO101Follower(
        SO101FollowerConfig(port=FOLLOWER_PORT, id=FOLLOWER_ID, disable_torque_on_disconnect=False)
    )
    leader.connect()
    follower.connect()
    cam = _open_cam()
    model, data = motion.load()
    renderer = motion.make_renderer(model, width=480, height=360)
    tick = 0
    try:
        while not stop.is_set():
            started = time.perf_counter()
            action = leader.get_action()
            follower.send_action(action)
            obs = follower.get_observation()
            motion.apply_action(model, data, obs)
            tick += 1
            if tick % 3 == 0:
                leader_d = {k: round(float(v), 2) for k, v in action.items()}
                follower_d = {k: round(float(v), 2) for k, v in obs.items()}
                delta_d = {k: round(follower_d[k] - leader_d[k], 2) for k in leader_d if k in follower_d}
                event: dict = {
                    "stage": "mirror",
                    "joints": follower_d,
                    "sim_jpeg": motion.render_jpeg(renderer, data),
                    "tip_xy": motion.tip_xy(model, data),
                    "mirror": {
                        "leader": leader_d,
                        "follower": follower_d,
                        "delta": delta_d,
                        "tip_xyz": [round(float(v), 4) for v in data.site("gripperframe").xpos],
                    },
                    "message": "espejo sim-to-real activo",
                }
                if cam is not None:
                    photo = _cam_jpeg(cam)
                    if photo is not None:
                        event["photo_jpeg"] = photo
                live.publish(event)
            delay = DT - (time.perf_counter() - started)
            if delay > 0:
                time.sleep(delay)
    finally:
        renderer.close()
        if cam is not None:
            cam.disconnect()
        if follower.is_connected:
            follower.disconnect()
        if leader.is_connected:
            leader.disconnect()
        live.publish({"stage": "idle", "message": "espejo detenido"})


def _open_cam() -> see.OpenCVCamera | None:
    """Open the overhead camera, or None if it is busy or missing.

    Teleop keeps running without a picture; the 3D twin does not depend on it.
    """
    try:
        return see.open_cam()
    except Exception as exc:
        print(f"cámara no disponible: {exc}", flush=True)
        return None


def _cam_jpeg(cam) -> str | None:
    """Downscale one frame for the live viewer. A bad read is skipped."""
    try:
        frame = cv2.resize(cam.read(), (320, 240), interpolation=cv2.INTER_AREA)
        return see.jpeg_b64(frame)
    except Exception:
        return None


def main() -> None:
    """Console: Enter connects, a second Enter saves the grasp pose and closes."""
    print("Mueve el leader hasta el agarre vertical que quieras.")
    input("Enter para conectar leader+follower... ")
    stop = threading.Event()
    threading.Thread(
        target=lambda: (input("Enter guarda la pose y cierra... "), stop.set()), daemon=True
    ).start()
    teach(stop)


if __name__ == "__main__":
    main()
