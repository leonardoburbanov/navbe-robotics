"""Drive the SO-101 follower from the spare webcam with MuJoCo IK."""

from __future__ import annotations

import os
import signal
import time
from pathlib import Path

import cv2
import mediapipe as mp
import mujoco
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

try:
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

ROOT = Path(__file__).resolve().parents[1]
XML = ROOT / "Simulation" / "SO101" / "scene.xml"
HAND_TASK = ROOT / "hand_landmarker.task"
PORT = "COM4"
ROBOT_ID = "follower"
CAMERA = 2
USE_DEGREES = True
GRIPPER_UNIT = "percent"

ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
ROLL = "wrist_roll"
GRIP = "gripper"
JOINTS = ARM + [ROLL, GRIP]
SPEED = 0.05
LAM = 0.05
DT = 1.0 / 30.0
MAX_STEP = np.deg2rad(2.0)
FLEX_LIMIT = np.deg2rad(85.9)

# Image delta across the full frame maps to about 0.25 m at the gripper.
XY_SPAN_M = 0.25
# Doubling closeness (palm px / palm m) reaches 0.20 m forward.
DEPTH_SPAN_M = 0.20
BOX_XY = 0.20
PINCH_CLOSE_M = 0.03
PINCH_OPEN_M = 0.08
# Index MCP and pinky MCP: palm width survives pinches better than wrist-to-tip.
PALM = (5, 17)
# Webcam frames are mirrored; EMA kills jitter in the depth proxy.
DEPTH_EMA = 0.25

CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
stop = False


def request_stop(signum: int, _frame: object) -> None:
    """Stop the loop. Raising here deadlocks MediaPipe's worker threads."""
    global stop
    stop = True


def for_detection(frame: cv2.typing.MatLike) -> cv2.typing.MatLike:
    """Raise local contrast so a hand survives a blown-out white ceiling."""
    lightness, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    return cv2.cvtColor(cv2.merge((CLAHE.apply(lightness), a, b)), cv2.COLOR_LAB2BGR)


def load_ik() -> tuple[mujoco.MjModel, mujoco.MjData, dict[str, object]]:
    """Load the SO-101 scene and the addresses the DLS step needs."""
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    ctx = {
        "arm_j": np.array([model.joint(n).id for n in ARM]),
        "arm_q": np.array([model.joint(n).qposadr.item() for n in ARM]),
        "arm_dof": np.array([model.joint(n).dofadr.item() for n in ARM]),
        "grip_j": model.joint(GRIP).id,
        "grip_q": model.joint(GRIP).qposadr.item(),
        "grip_range": model.jnt_range[model.joint(GRIP).id],
        "qadr": {n: model.joint(n).qposadr.item() for n in JOINTS},
        "site": model.site("gripperframe").id,
    }
    return model, data, ctx


def to_rad(model: mujoco.MjModel, name: str, value: float) -> float:
    """Convert a LeRobot joint reading into radians for MuJoCo."""
    if USE_DEGREES and name != GRIP:
        return float(np.deg2rad(value))
    low, high = model.jnt_range[model.joint(name).id]
    return float(low + (value + 100.0) / 200.0 * (high - low))


def action_dict(model: mujoco.MjModel, data: mujoco.MjData, ctx: dict[str, object]) -> dict[str, float]:
    """Build the joint command LeRobot expects from the current MuJoCo pose."""
    qadr = ctx["qadr"]
    grip_q = ctx["grip_q"]
    grip_low, grip_high = ctx["grip_range"]
    out = {f"{n}.pos": float(np.rad2deg(data.qpos[qadr[n]])) for n in ARM + [ROLL]}
    if GRIPPER_UNIT == "percent":
        t = (float(data.qpos[grip_q]) - grip_low) / (grip_high - grip_low)
        out["gripper.pos"] = float(np.clip(t, 0.0, 1.0) * 100.0)
    else:
        out["gripper.pos"] = float(np.rad2deg(data.qpos[grip_q]))
    return out


def dls_xyz(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ctx: dict[str, object],
    v_xyz: np.ndarray,
) -> np.ndarray:
    """One damped least-squares step of the four arm joints toward v_xyz."""
    arm_j = ctx["arm_j"]
    arm_q = ctx["arm_q"]
    arm_dof = ctx["arm_dof"]
    site = ctx["site"]
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, site)
    J = jacp[:, arm_dof]
    dq = J.T @ np.linalg.solve(J @ J.T + (LAM**2) * np.eye(3), v_xyz)
    step = np.clip(dq * DT, -MAX_STEP, MAX_STEP)
    q = data.qpos[arm_q] + step
    low, high = model.jnt_range[arm_j].T
    q = np.clip(q, low, high)
    q[3] = np.clip(q[3], -FLEX_LIMIT, FLEX_LIMIT)
    return q


def check_ik_step() -> None:
    """Assert a known site error steps inside MAX_STEP and the joint limits."""
    model, data, ctx = load_ik()
    mujoco.mj_forward(model, data)
    before = data.qpos[ctx["arm_q"]].copy()
    q = dls_xyz(model, data, ctx, np.array([SPEED, 0.0, 0.0]))
    low, high = model.jnt_range[ctx["arm_j"]].T
    assert np.all(np.abs(q - before) <= MAX_STEP + 1e-9), "joint step exceeded MAX_STEP"
    assert np.all(q >= low - 1e-9) and np.all(q <= high + 1e-9), "joint left its range"
    assert -FLEX_LIMIT - 1e-9 <= q[3] <= FLEX_LIMIT + 1e-9, "wrist flex left its cap"


def pinch_m(world) -> float:
    """Thumb tip to index tip distance in meters."""
    return float(
        ((world[4].x - world[8].x) ** 2 + (world[4].y - world[8].y) ** 2 + (world[4].z - world[8].z) ** 2) ** 0.5
    )


def closeness(marks, world, width: int, height: int) -> float:
    """Return a larger value when the hand is closer to the camera.

    Palm width in pixels over palm width in meters. World length stays ~fixed;
    image length grows as 1/depth, so the ratio tracks approach without caring
    about finger curl as much as wrist-to-tip did.
    """
    a, b = PALM
    px = float(np.hypot((marks[a].x - marks[b].x) * width, (marks[a].y - marks[b].y) * height))
    meters = float(
        np.linalg.norm(
            (world[a].x - world[b].x, world[a].y - world[b].y, world[a].z - world[b].z)
        )
    )
    return px / max(meters, 1e-4)


def target_from_hand(
    wrist_x: float,
    wrist_y: float,
    close: float,
    origin_xy: np.ndarray,
    origin_close: float,
    start_pose: np.ndarray,
    forward_xy: np.ndarray,
) -> np.ndarray:
    """Map the current hand into a gripper target around the start pose.

    The webcam is mirrored, so image deltas are negated. Closer to the camera
    reaches forward; farther reaches back. Height stays at the start pose.
    """
    dx = -(wrist_x - origin_xy[0]) * XY_SPAN_M
    dy = -(wrist_y - origin_xy[1]) * XY_SPAN_M
    depth = (close / max(origin_close, 1e-6) - 1.0) * DEPTH_SPAN_M
    # Mirrored ceiling cam: image x -> -robot y, image y -> -robot x, depth -> reach.
    target = start_pose.copy()
    target[0] += dy + forward_xy[0] * depth
    target[1] += dx + forward_xy[1] * depth
    target[0] = float(np.clip(target[0], start_pose[0] - BOX_XY, start_pose[0] + BOX_XY))
    target[1] = float(np.clip(target[1], start_pose[1] - BOX_XY, start_pose[1] + BOX_XY))
    target[2] = float(start_pose[2])
    return target


def grip_from_pinch(pinch: float, grip_low: float, grip_high: float) -> float:
    """Map pinch meters into the MuJoCo gripper joint. Closed is the low end."""
    if pinch <= PINCH_CLOSE_M:
        return float(grip_low)
    if pinch >= PINCH_OPEN_M:
        return float(grip_high)
    t = (pinch - PINCH_CLOSE_M) / (PINCH_OPEN_M - PINCH_CLOSE_M)
    return float(grip_low + t * (grip_high - grip_low))


def open_camera() -> tuple[cv2.VideoCapture, float]:
    """Open the spare webcam and dim it for the white ceiling."""
    cap = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW)
    brightness = cap.get(cv2.CAP_PROP_BRIGHTNESS)
    cap.set(cv2.CAP_PROP_BRIGHTNESS, 80)
    return cap, brightness


def follow() -> None:
    """Track one hand and drive the follower until Esc or Ctrl+C."""
    signal.signal(signal.SIGINT, request_stop)
    model, data, ctx = load_ik()
    landmarker = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(HAND_TASK)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.3,
            min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
    )
    robot = SO101Follower(
        SO101FollowerConfig(port=PORT, id=ROBOT_ID, disable_torque_on_disconnect=False)
    )
    robot.connect()
    obs = robot.get_observation()
    for name in JOINTS:
        data.qpos[ctx["qadr"][name]] = to_rad(model, name, float(obs[f"{name}.pos"]))
    mujoco.mj_forward(model, data)
    robot.send_action(action_dict(model, data, ctx))

    cap, brightness = open_camera()
    origin_xy: np.ndarray | None = None
    origin_close = 0.0
    close_ema = 0.0
    start_pose: np.ndarray | None = None
    forward_xy = np.array([1.0, 0.0])
    stamp = 0
    try:
        while cap.isOpened() and not stop:
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break
            stamp += 33
            h, w = frame.shape[:2]
            detected = for_detection(frame)
            img = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(detected, cv2.COLOR_BGR2RGB),
            )
            hands = landmarker.detect_for_video(img, stamp)
            if hands.hand_landmarks and hands.hand_world_landmarks:
                marks = hands.hand_landmarks[0]
                world = hands.hand_world_landmarks[0]
                wrist = marks[0]
                close_now = closeness(marks, world, w, h)
                if origin_xy is None:
                    origin_xy = np.array([wrist.x, wrist.y], dtype=float)
                    origin_close = max(close_now, 1e-6)
                    close_ema = close_now
                    start_pose = data.site_xpos[ctx["site"]].copy()
                    shoulder = data.body("shoulder").xpos[:2]
                    reach = start_pose[:2] - shoulder
                    length = float(np.linalg.norm(reach))
                    forward_xy = np.array([1.0, 0.0]) if length < 1e-4 else reach / length
                else:
                    close_ema = DEPTH_EMA * close_now + (1.0 - DEPTH_EMA) * close_ema
                target = target_from_hand(
                    wrist.x, wrist.y, close_ema, origin_xy, origin_close, start_pose, forward_xy
                )
                error = target - data.site_xpos[ctx["site"]]
                v = np.clip(error, -SPEED, SPEED)
                data.qpos[ctx["arm_q"]] = dls_xyz(model, data, ctx, v)
                data.qpos[ctx["grip_q"]] = grip_from_pinch(
                    pinch_m(world), *ctx["grip_range"]
                )
                mujoco.mj_forward(model, data)
                robot.send_action(action_dict(model, data, ctx))
                for p in marks[1:]:
                    cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3, (0, 255, 0), -1)
                center = (int(wrist.x * w), int(wrist.y * h))
                cv2.circle(frame, center, 9, (0, 0, 0), 2)
                cv2.circle(frame, center, 6, (255, 80, 0), -1)
                tip = data.site_xpos[ctx["site"]]
                depth_ratio = close_ema / max(origin_close, 1e-6)
                cv2.putText(
                    frame,
                    f"pinza {tip[0]:+.3f} {tip[1]:+.3f}  depth {depth_ratio:.2f}",
                    (10, 30),
                    0,
                    0.7,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(frame, "hold", (10, 30), 0, 0.8, (0, 140, 255), 2)
            cv2.imshow("hand follower", frame)
            if cv2.waitKey(1) == 27:
                break
            delay = DT - (time.perf_counter() - t0)
            if delay > 0:
                time.sleep(delay)
    finally:
        try:
            landmarker.close()
        except Exception:
            pass
        if brightness >= 0:
            cap.set(cv2.CAP_PROP_BRIGHTNESS, brightness)
        cap.release()
        cv2.destroyAllWindows()
        robot.disconnect()
    # ponytail: MediaPipe worker threads are non-daemon and block shutdown after Ctrl+C.
    os._exit(0)


if __name__ == "__main__":
    check_ik_step()
    follow()
