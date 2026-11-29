"""Watch the sheet and smoothly return the marker whenever it is moved outside."""

import json
import os
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

import p8_mirar
import p12_agarrar as kin
import p16_mapear as mapped
import p17_alinear as wrist
import p18_llevar as carry
import p20_dentro as dentro
import p22_reposo as park

PORT = "COM4"
ROBOT_ID = "follower"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SHOT = Path(__file__).resolve().parent / "p21_frame.jpg"
TRIALS = Path(__file__).resolve().parent / "data" / "trials"
SERVO_ACCEL = 80
POLL_SECONDS = 3.0


def track(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, float]]:
    """Solve key postures and connect them with cosine-eased joint trajectories."""
    frames: list[dict[str, float]] = []
    _rest(model, data)
    q_rest = data.qpos.copy()

    wrist.posture(model, data)
    flex = float(data.qpos[model.joint("wrist_flex").qposadr.item()])
    roll_i = model.joint("wrist_roll").qposadr.item()
    roll = float(data.qpos[roll_i])
    grip_j = model.joint("gripper")
    grip_i = grip_j.qposadr.item()
    closed = float(model.jnt_range[grip_j.id][0])
    opened = float(model.jnt_range[grip_j.id][1])

    tip = data.site("gripperframe").xpos.copy()
    paper = data.geom("paper").xpos.copy()
    pick_xy = tip[:2].copy()
    pick_z = float(paper[2]) + 0.008

    q_hover_pick_open = _solve_point(
        model, data, np.array([pick_xy[0], pick_xy[1], pick_z + 0.05]), flex, roll, opened
    )
    q_pick_open = _solve_point(
        model, data, np.array([pick_xy[0], pick_xy[1], pick_z]), flex, roll, opened
    )
    q_pick_closed = q_pick_open.copy()
    q_pick_closed[grip_i] = closed
    q_hover_pick_closed = q_hover_pick_open.copy()
    q_hover_pick_closed[grip_i] = closed

    # Compensate the tip-to-marker offset measured in trials so the marker lands on paper center.
    drop_xy = paper[:2] + np.array([0.035, 0.010])
    cruise_z = float(paper[2]) + 0.06
    place_z = float(paper[2]) + 0.008

    # Walk IK across the table so the solver stays in the same elbow branch.
    data.qpos[:] = q_hover_pick_closed
    mujoco.mj_forward(model, data)
    for t in np.linspace(0.0, 1.0, 8):
        step_xy = pick_xy + (drop_xy - pick_xy) * float(t)
        q_hover_place_closed = _solve_point(
            model, data, np.array([step_xy[0], step_xy[1], cruise_z]), flex, roll, closed
        )
    q_place_closed = _solve_point(
        model, data, np.array([drop_xy[0], drop_xy[1], place_z]), flex, roll, closed
    )
    q_place_open = q_place_closed.copy()
    q_place_open[grip_i] = opened
    q_hover_place_open = q_hover_place_closed.copy()
    q_hover_place_open[grip_i] = opened

    segments = [
        (q_rest, q_hover_pick_open, 1.6),
        (q_hover_pick_open, q_pick_open, 1.2),
        (q_pick_open, q_pick_closed, 0.7),
        (q_pick_closed, q_hover_pick_closed, 1.0),
        (q_hover_pick_closed, q_hover_place_closed, 1.4),
        (q_hover_place_closed, q_place_closed, 1.2),
        (q_place_closed, q_place_open, 0.6),
        (q_place_open, q_hover_place_open, 0.9),
        (q_hover_place_open, q_rest, 1.6),
    ]
    for start_q, end_q, seconds in segments:
        _ease(model, data, start_q, end_q, seconds, frames)
    return frames


def _solve_point(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    goal: np.ndarray,
    flex: float,
    roll: float,
    grip: float,
) -> np.ndarray:
    """Solve arm joints for a Cartesian tip goal with wrist flex and roll locked."""
    wrist._reach(model, data, goal, flex, tol=0.002)
    data.qpos[model.joint("wrist_roll").qposadr.item()] = roll
    data.qpos[model.joint("gripper").qposadr.item()] = grip
    mujoco.mj_forward(model, data)
    return data.qpos.copy()


def _ease(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    start_q: np.ndarray,
    end_q: np.ndarray,
    seconds: float,
    frames: list[dict[str, float]],
) -> None:
    """Cosine-interpolate all joints together so velocity starts and ends at zero."""
    steps = max(2, int(round(seconds / kin.DT)))
    for t in np.linspace(0.0, 1.0, steps):
        s = 0.5 - 0.5 * float(np.cos(np.pi * float(t)))
        data.qpos[:] = start_q + (end_q - start_q) * s
        mujoco.mj_forward(model, data)
        frames.append(action_dict(model, data))


def _rest(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Put the virtual arm at the parked pose. The gripper stays open for the grasp."""
    for name, deg in park.REST.items():
        if name == "gripper":
            continue
        data.qpos[model.joint(name).qposadr.item()] = np.deg2rad(deg)
    mujoco.mj_forward(model, data)


def action_dict(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, float]:
    """Joint targets in the units the follower expects: degrees, gripper 0 to 100."""
    out = {
        f"{name}.pos": float(np.rad2deg(data.qpos[model.joint(name).qposadr.item()]))
        for name in JOINTS[:-1]
    }
    low, high = model.jnt_range[model.joint("gripper").id]
    grip = float(data.qpos[model.joint("gripper").qposadr.item()])
    out["gripper.pos"] = float(np.clip((grip - low) / (high - low), 0.0, 1.0) * 100.0)
    return out


def _smooth_servos(robot) -> None:
    """Lower STS3215 hardware acceleration from 254 (step snap) to a gentle ramp."""
    for motor in robot.bus.motors:
        if robot.bus._has_register(motor, "Acceleration"):
            robot.bus.write("Acceleration", motor, SERVO_ACCEL)


def main() -> None:
    """Watch the sheet every few seconds and smoothly return the marker when outside."""
    p8_mirar.load_env(Path(__file__).resolve().parent / ".env")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Falta OPENROUTER_API_KEY en .env.")
    try:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    model, data = kin.load()
    cam = p8_mirar.open_cam(p8_mirar.INDEX)
    robot = SO101Follower(
        SO101FollowerConfig(port=PORT, id=ROBOT_ID, disable_torque_on_disconnect=False)
    )
    robot.connect()
    _smooth_servos(robot)
    try:
        input("Vigilando la hoja (Enter inicia, Ctrl+C detiene)... ")
        while True:
            frame = p8_mirar.latest_frame(cam)
            try:
                layout = mapped.put_calibrated(model, data, frame)
            except RuntimeError as error:
                print(f"[esperando] {error}")
                time.sleep(POLL_SECONDS)
                continue
            cv2.imwrite(str(SHOT), layout["drawn"])
            if carry._covered(model, data):
                print("[ok] Marcador dentro de la hoja.")
                time.sleep(POLL_SECONDS)
                continue
            context = dentro.pose_text(model, data)
            choice = p8_mirar.decide(p8_mirar.jpeg_b64(frame), context)
            print(
                json.dumps(
                    {
                        "marker_xy": layout["marker_xy"],
                        "paper_xy": layout["paper_xy"],
                        "yaw_deg": layout["yaw_deg"],
                        "map": context,
                        **choice,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            if choice["task"] != p8_mirar.PUT_INSIDE:
                time.sleep(POLL_SECONDS)
                continue
            obs = robot.get_observation()
            frames = track(model, data)
            trial = _save_trial(layout, choice, frames)
            print(f"ejecutando ({len(frames)} frames, {len(frames) * kin.DT:.1f}s) -> {trial.name}")
            _blend(robot, obs, frames[0])
            _play(robot, frames)
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        print("\nDetenido.")
    finally:
        cam.disconnect()
        robot.disconnect()


def _blend(robot, obs: dict, first: dict[str, float]) -> None:
    """Cosine-ease from the current follower pose to the first trajectory frame."""
    start = {key: float(obs[key]) for key in first}
    diff = max(abs(first[key] - start[key]) for key in first)
    steps = max(2, int(round(max(diff / 45.0, 0.4) / kin.DT)))
    for t in np.linspace(0.0, 1.0, steps):
        s = 0.5 - 0.5 * float(np.cos(np.pi * float(t)))
        action = {key: start[key] + (first[key] - start[key]) * s for key in first}
        robot.send_action(action)
        time.sleep(kin.DT)


def _save_trial(layout: dict, choice: dict, frames: list[dict[str, float]]) -> Path:
    """Keep the photo, the map, and the joint path for this run."""
    folder = TRIALS / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "frame.jpg"), layout["drawn"])
    names = [f"{name}.pos" for name in JOINTS]
    joints = np.array([[frame[name] for name in names] for frame in frames], dtype=np.float32)
    np.savez_compressed(folder / "joints.npz", names=np.array(names), joints=joints)
    meta = {
        "marker_xy": layout["marker_xy"],
        "paper_xy": layout["paper_xy"],
        "yaw_deg": layout["yaw_deg"],
        "task": choice.get("task"),
        "n_frames": len(frames),
        "seconds": round(len(frames) * kin.DT, 1),
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return folder


def _play(robot, frames: list[dict[str, float]]) -> None:
    """Send the recorded targets at the same rate as the sim."""
    for action in frames:
        started = time.perf_counter()
        robot.send_action(action)
        delay = kin.DT - (time.perf_counter() - started)
        if delay > 0:
            time.sleep(delay)


if __name__ == "__main__":
    main()
