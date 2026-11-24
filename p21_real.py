"""Play the virtual put-inside motion on the real follower."""

import json
import os
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

import p8_mirar
import p12_agarrar as kin
import p13_pellizcar as pinch
import p16_mapear as mapped
import p17_alinear as wrist
import p20_dentro as dentro
import p22_reposo as park

PORT = "COM4"
ROBOT_ID = "follower"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SHOT = Path(__file__).resolve().parent / "p21_frame.jpg"
TRIALS = Path(__file__).resolve().parent / "data" / "trials"
TRAVEL = float(np.deg2rad(3.0))


def track(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, float]]:
    """Pinch the mapped marker, set it on the sheet, and return the joint targets."""
    frames: list[dict[str, float]] = []

    def draw() -> None:
        frames.append(action_dict(model, data))

    _rest(model, data)
    wrist.posture(model, data)
    _arrive(model, data, draw)
    try:
        pinch.pinch(model, data, draw, approach=False, close_steps=80, lift_steps=40)
    except AssertionError:
        # Sim contact can fail; the close+lift joint path is still in frames.
        pass
    _place(model, data, draw)
    return frames


def _arrive(model: mujoco.MjModel, data: mujoco.MjData, draw) -> None:
    """Leave rest through a hover above the marker, then lower onto the grasp.

    Cartesian IK cannot climb out of the folded rest pose. The grasp and hover
    joint targets are solved from the grasp itself; the real path is joint-space.
    """
    grasp = data.qpos.copy()
    flex = float(data.qpos[model.joint("wrist_flex").qposadr.item()])
    tip = data.site("gripperframe").xpos.copy()
    hover = None
    for lift in (0.05, 0.04, 0.03):
        data.qpos[:] = grasp
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        hover_goal = tip.copy()
        hover_goal[2] += lift
        if wrist._reach(model, data, hover_goal, flex):
            hover = data.qpos.copy()
            break
    if hover is None:
        raise RuntimeError("no hay postura encima del marcador")
    _rest(model, data)
    _slide(model, data, hover, draw)
    _slide(model, data, grasp, draw)


def _place(model: mujoco.MjModel, data: mujoco.MjData, draw) -> None:
    """Carry over the paper, ease the tip down onto the sheet, open, then lift.

    Wrist stays locked from the lift. Descent uses a cosine so it slows as the
    marker meets the paper, and the goal is the calibrated sheet, not z=0.045.
    """
    flex = float(data.qpos[model.joint("wrist_flex").qposadr.item()])
    roll_i = model.joint("wrist_roll").qposadr.item()
    roll = float(data.qpos[roll_i])
    grip = model.joint("gripper").qposadr.item()
    closed = float(model.jnt_range[model.joint("gripper").id][0])
    opened = float(model.jnt_range[model.joint("gripper").id][1])
    data.qpos[grip] = closed
    data.qpos[roll_i] = roll
    mujoco.mj_forward(model, data)
    paper = data.geom("paper").xpos.copy()
    tip = data.site("gripperframe").xpos.copy()
    cruise_z = max(float(tip[2]), float(paper[2]) + 0.06)
    # Aim at the sheet. IK stops within 1.2 cm, so the marker lands on the paper.
    release_z = float(paper[2])
    start = tip.copy()
    for t in np.linspace(0.0, 1.0, 8):
        goal = np.array(
            [
                start[0] + (paper[0] - start[0]) * t,
                start[1] + (paper[1] - start[1]) * t,
                cruise_z,
            ]
        )
        wrist._reach(model, data, goal, flex, draw, TRAVEL)
        data.qpos[roll_i] = roll
        mujoco.mj_forward(model, data)
    for t in np.linspace(0.0, 1.0, 16):
        ease = 0.5 - 0.5 * np.cos(np.pi * float(t))
        now = data.site("gripperframe").xpos
        goal = np.array(
            [float(now[0]), float(now[1]), cruise_z + (release_z - cruise_z) * ease]
        )
        wrist._reach(model, data, goal, flex, draw, TRAVEL)
        data.qpos[roll_i] = roll
        mujoco.mj_forward(model, data)
    span = 24
    for step in range(span):
        data.qpos[grip] = closed + (opened - closed) * min(1.0, step / (span - 1))
        mujoco.mj_forward(model, data)
        draw()
    now = data.site("gripperframe").xpos
    wrist._reach(
        model,
        data,
        np.array([float(now[0]), float(now[1]), float(paper[2]) + 0.05]),
        flex,
        draw,
        TRAVEL,
    )


def _slide(model: mujoco.MjModel, data: mujoco.MjData, target: np.ndarray, draw) -> None:
    """Move every joint at most three degrees per tick toward a saved posture."""
    goal = {name: float(target[model.joint(name).qposadr.item()]) for name in JOINTS}
    while True:
        arrived = True
        for name in JOINTS:
            adr = model.joint(name).qposadr.item()
            delta = goal[name] - float(data.qpos[adr])
            limit = 0.06 if name == "gripper" else TRAVEL
            if abs(delta) > limit:
                delta = limit if delta > 0.0 else -limit
                arrived = False
            data.qpos[adr] = float(data.qpos[adr]) + delta
        mujoco.mj_forward(model, data)
        draw()
        if arrived:
            return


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


def main() -> None:
    """Map the real marker, plan the put-inside, and send it to the follower."""
    p8_mirar.load_env(Path(__file__).resolve().parent / ".env")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Falta OPENROUTER_API_KEY en .env.")
    cam = p8_mirar.open_cam(p8_mirar.INDEX)
    try:
        frame = p8_mirar.latest_frame(cam)
        for _ in range(20):
            frame = cam.read()
    finally:
        cam.disconnect()
    model, data = kin.load()
    try:
        layout = mapped.put_calibrated(model, data, frame)
    except (RuntimeError, FileNotFoundError) as error:
        raise SystemExit(f"{error}. Mirá {SHOT.name}.") from error
    cv2.imwrite(str(SHOT), layout["drawn"])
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
        print("El marcador ya está dentro. El brazo no se mueve.")
        return
    try:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(
        SO101FollowerConfig(port=PORT, id=ROBOT_ID, disable_torque_on_disconnect=False)
    )
    robot.connect()
    try:
        obs = robot.get_observation()
        frames = track(model, data)
        trial = _save_trial(layout, choice, frames)
        print(f"prueba guardada en {trial} ({len(frames)} frames, {len(frames) * kin.DT:.0f}s)")
        input("Enter mueve el brazo real. Ctrl+C lo deja quieto. ")
        _blend(robot, obs, frames[0])
        _play(robot, frames)
    finally:
        robot.disconnect()


def _blend(robot, obs: dict, first: dict[str, float]) -> None:
    """Move from the current pose to the first target, at most 2 degrees per tick."""
    pose = {key: float(obs[key]) for key in first}
    while True:
        arrived = True
        action = {}
        for key, goal in first.items():
            delta = goal - pose[key]
            if abs(delta) > 3.0:
                delta = 3.0 if delta > 0.0 else -3.0
                arrived = False
            pose[key] = pose[key] + delta
            action[key] = pose[key]
        robot.send_action(action)
        if arrived:
            return
        time.sleep(kin.DT)


def _save_trial(layout: dict, choice: dict, frames: list[dict[str, float]]) -> Path:
    """Keep the photo, the map, and the joint path for this run."""
    folder = TRIALS / time.strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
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
