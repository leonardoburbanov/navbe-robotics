"""Calibrate the fixed overhead camera to the follower table plane.

Manual pass (servos free): touch the four paper corners with the tip, then click them on a photo.
Torque pass (--hover): click the sheet corners on a clean photo with the arm parked, jog four
probe points on the table with W/S and click the physical tip, then fit the camera-robot homography.

Tips are saved after the manual pass, so you can rerun only the clicks:
  uv run python -m so101.calibrate --clicks
"""

from __future__ import annotations

import json
import sys
import time

import cv2
import mujoco
import numpy as np
import pygame

from so101 import motion
from so101 import park
from so101 import paths
from so101 import see
from so101 import table

try:
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT = "COM4"
ROBOT_ID = "follower"
SERVO_P = 24
JOINTS = motion.JOINTS
# Robot-frame XY of the four probe points. They must sit inside the overhead view.
PROBE_XY = np.array([[0.18, 0.06], [0.18, -0.05], [0.28, -0.05], [0.28, 0.06]], dtype=np.float64)
PROBE_START_Z = 0.03
PROBE_STEP = 0.002
# ponytail: safety floor for W/S jogging. The table height is unknown before the first run.
PROBE_MIN_Z = -0.02
CORNERS = [
    "1/4 cerca-izquierda",
    "2/4 cerca-derecha",
    "3/4 lejos-derecha",
    "4/4 lejos-izquierda",
]


def tip_from_obs(model: mujoco.MjModel, data: mujoco.MjData, obs: dict) -> np.ndarray:
    """Forward-kinematics physical fixed-pad tip from the follower joint reading."""
    motion.apply_action(model, data, {f"{name}.pos": float(obs[f"{name}.pos"]) for name in JOINTS})
    return data.geom("pad_fixed").xpos.copy()


def record_tips() -> np.ndarray:
    """Free the follower, save four tip poses, and grab one overhead photo."""
    park.require_serial(PORT)
    model, data = motion.load()
    robot = SO101Follower(
        SO101FollowerConfig(port=PORT, id=ROBOT_ID, disable_torque_on_disconnect=False)
    )
    robot.bus.connect()
    tips: list[np.ndarray] = []
    joints: list[list[float]] = []
    try:
        present = robot.bus.sync_read("Present_Position")
        pose = {name: float(present[name]) for name in JOINTS}
        robot.bus.sync_write("Goal_Position", pose)
        robot.bus.enable_torque()
        print("Sujeta el follower.")
        input("Enter suelta los servos para moverlo a mano... ")
        robot.bus.disable_torque(num_retry=5)
        for label in CORNERS:
            input(f"Pon la punta en {label}. Enter guarda. ")
            present = robot.bus.sync_read("Present_Position")
            obs = {f"{name}.pos": float(present[name]) for name in JOINTS}
            tip = tip_from_obs(model, data, obs)
            tips.append(tip)
            joints.append([float(obs[f"{name}.pos"]) for name in JOINTS])
            print(f"  tip {np.round(tip, 4)}")
        input("Lleva el brazo fuera de la hoja (reposo) y pulsa Enter para la foto... ")
    finally:
        if robot.bus.is_connected:
            robot.bus.disconnect(disable_torque=True)

    cam = see.open_cam()
    try:
        frame = see.latest_frame(cam)
        for _ in range(20):
            frame = cam.read()
    finally:
        cam.disconnect()
    cv2.imwrite(str(paths.CALIB_SHOT), frame)
    tips_arr = np.array(tips, dtype=np.float64)
    paths.TIPS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(paths.TIPS, tips=tips_arr, joints=np.array(joints, dtype=np.float64))
    print(f"tips -> {paths.TIPS}")
    print(f"foto -> {paths.CALIB_SHOT}")
    return tips_arr


def click_corners(frame_bgr: np.ndarray) -> np.ndarray:
    """Ask for four pixel clicks on the overhead photo, same corner order."""
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    h, w = rgb.shape[:2]
    pygame.init()
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption("clic 4 esquinas | z deshace | q cancela")
    font = pygame.font.SysFont("consolas", 22)
    clock = pygame.time.Clock()
    points: list[tuple[int, int]] = []
    try:
        while len(points) < 4:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    raise SystemExit("calibracion cancelada")
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_q:
                        raise SystemExit("calibracion cancelada")
                    if event.key == pygame.K_z and points:
                        points.pop()
                        print("deshecho")
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    points.append(event.pos)
                    print(f"pixel {CORNERS[len(points) - 1]}: {event.pos}")
            surface = pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")
            screen.blit(surface, (0, 0))
            for i, point in enumerate(points):
                pygame.draw.circle(screen, (0, 220, 0), point, 8)
                screen.blit(font.render(str(i + 1), True, (0, 255, 0)), (point[0] + 10, point[1] - 10))
            label = CORNERS[len(points)] if len(points) < 4 else "listo"
            screen.blit(font.render(f"clic {label}   (z deshace)", True, (255, 255, 0)), (8, 8))
            pygame.display.flip()
            clock.tick(30)
    finally:
        pygame.quit()
    return np.array(points, dtype=np.float64)


def finish(tips: np.ndarray) -> None:
    """Build the homography from saved tips and four photo clicks."""
    if not paths.CALIB_SHOT.is_file():
        raise SystemExit(f"falta la foto {paths.CALIB_SHOT.name}. Corre sin --clicks primero.")
    frame = cv2.imread(str(paths.CALIB_SHOT))
    if frame is None:
        raise SystemExit(f"no pude leer {paths.CALIB_SHOT}")
    print("Abre la ventana pygame. Clic las 4 esquinas en orden:")
    for label in CORNERS:
        print(f"  {label}")
    pixels = click_corners(frame)
    robot_xy = tips[:, :2].astype(np.float64)
    homography, mask = cv2.findHomography(pixels, robot_xy, method=0)
    if homography is None:
        raise RuntimeError("no salio la homografia")
    paths.CALIB.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        paths.CALIB,
        pixels=pixels,
        tips=tips,
        robot_xy=robot_xy,
        H=homography,
        inliers=mask,
    )
    check = cv2.perspectiveTransform(pixels.reshape(1, -1, 2), homography).reshape(-1, 2)
    err = np.linalg.norm(check - robot_xy, axis=1)
    order = ((0, 1), (1, 2), (2, 3), (3, 0))
    edges = [float(np.linalg.norm(robot_xy[a] - robot_xy[b])) for a, b in order]
    print(f"guardado {paths.CALIB}")
    print(f"error_xy_m={np.round(err, 4)}")
    print(
        "lados_cm cerca derecha lejos izquierda: "
        + " ".join(f"{edge * 100:.1f}" for edge in edges)
    )
    if abs(edges[0] - edges[2]) > 0.015 or abs(edges[1] - edges[3]) > 0.015:
        print("[aviso] esos lados no cierran un rectangulo. Repite las 4 esquinas con la punta en la hoja.")


def _move_smooth(robot, target: dict[str, float], seconds: float = 1.6) -> None:
    """Cosine-ease the follower under torque from its current pose to target."""
    obs = robot.get_observation()
    start = {key: float(obs[key]) for key in target}
    steps = max(2, int(round(seconds / motion.DT)))
    for t in np.linspace(0.0, 1.0, steps):
        s = 0.5 - 0.5 * float(np.cos(np.pi * float(t)))
        action = {key: start[key] + (target[key] - start[key]) * s for key in target}
        robot.send_action(action)
        time.sleep(motion.DT)


def _probe_point(
    cam,
    robot,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    xy: np.ndarray,
    label: str,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Jog pad_fixed to (xy, z) under torque with W/S, then click its tip in the live photo."""
    pitch_world = np.deg2rad(92.3)
    roll = np.deg2rad(-125.0)
    closed = motion._hold_qpos(model)
    z = PROBE_START_Z

    def move_and_look() -> np.ndarray:
        """Drive pad_fixed to the current z and return a fresh overhead frame."""
        q = motion._solve_point(model, data, np.array([xy[0], xy[1], z]), pitch_world, roll, closed)
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        _move_smooth(robot, motion.action_dict(model, data), seconds=0.45)
        return see.latest_frame(cam)

    frame = move_and_look()
    rgb = np.ascontiguousarray(frame[:, :, ::-1])
    h, w = rgb.shape[:2]
    pygame.init()
    screen = pygame.display.set_mode((w, h))
    pygame.display.set_caption(f"{label} | W sube | S baja | clic en la punta | q cancela")
    font = pygame.font.SysFont("consolas", 22)
    clock = pygame.time.Clock()
    try:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_q):
                    raise SystemExit("calibracion cancelada")
                if event.type == pygame.KEYDOWN and event.key in (pygame.K_s, pygame.K_w):
                    step = PROBE_STEP if event.key == pygame.K_w else -PROBE_STEP
                    z = max(z + step, PROBE_MIN_Z)
                    rgb = np.ascontiguousarray(move_and_look()[:, :, ::-1])
                    print(f"  {label} z_cmd={z * 1000:.1f} mm")
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    tip = tip_from_obs(model, data, robot.get_observation())
                    print(f"  {label} tip={np.round(tip, 4)} pixel={event.pos}")
                    return tip, (float(event.pos[0]), float(event.pos[1]))
            surface = pygame.image.frombuffer(rgb.tobytes(), (w, h), "RGB")
            screen.blit(surface, (0, 0))
            screen.blit(
                font.render(f"{label}  z={z * 1000:.0f} mm  (W/S altura, clic = punta)", True, (255, 255, 0)),
                (8, 8),
            )
            pygame.display.flip()
            clock.tick(30)
    finally:
        pygame.quit()


def calibrate_hover() -> None:
    """Torque-on calibration: clean sheet corners, then a camera-robot homography from 4 table probes."""
    park.require_serial(PORT)
    model, data = motion.load()
    rest = {f"{name}.pos": float(park.REST[name]) for name in JOINTS}
    cam = see.open_cam()
    robot = SO101Follower(
        SO101FollowerConfig(
            port=PORT,
            id=ROBOT_ID,
            disable_torque_on_disconnect=False,
            position_p_coefficient=SERVO_P,
        )
    )
    robot.connect()
    try:
        # Arm parked = out of the overhead view, so the sheet corners are clicked on a clean photo.
        _move_smooth(robot, rest)
        time.sleep(0.4)
        sheet_pixels = click_corners(see.latest_frame(cam))
        probe_tips: list[np.ndarray] = []
        probe_pixels: list[tuple[float, float]] = []
        for k, xy in enumerate(PROBE_XY):
            tip, pixel = _probe_point(cam, robot, model, data, xy, f"sonda {k + 1}/4")
            probe_tips.append(tip)
            probe_pixels.append(pixel)
        _move_smooth(robot, rest)
    finally:
        cam.disconnect()
        if robot.is_connected:
            robot.disconnect()

    tips_arr = np.array(probe_tips, dtype=np.float64)
    probe_px = np.array(probe_pixels, dtype=np.float64)
    homography, mask = cv2.findHomography(probe_px, tips_arr[:, :2], method=0)
    if homography is None:
        raise RuntimeError("no salio la homografia")
    # The sheet lies on the same table plane as the probes, so project its corners with the same H.
    sheet_xy = table.pixel_to_xy(homography, sheet_pixels)
    sheet_tips = np.column_stack(
        [sheet_xy, [table.table_z_at(tips_arr, float(x), float(y)) for x, y in sheet_xy]]
    )
    paths.TIPS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(paths.TIPS, tips=sheet_tips)
    np.savez(
        paths.CALIB,
        pixels=sheet_pixels,
        tips=sheet_tips,
        robot_xy=sheet_xy,
        H=homography,
        inliers=mask,
    )
    check = cv2.perspectiveTransform(probe_px.reshape(1, -1, 2), homography).reshape(-1, 2)
    err = np.linalg.norm(check - tips_arr[:, :2], axis=1)
    order = ((0, 1), (1, 2), (2, 3), (3, 0))
    edges = [float(np.linalg.norm(sheet_xy[a] - sheet_xy[b])) for a, b in order]
    print(f"guardado {paths.CALIB} (modo --hover con torque)")
    print(f"error_sonda_mm={np.round(err * 1000, 1)}")
    print("lados_cm cerca derecha lejos izquierda: " + " ".join(f"{e * 100:.1f}" for e in edges))


def calibrate_touch_z() -> None:
    """Torque-on Z jog: lower pad_fixed in 2 mm steps until it touches the paper at 4 corners."""
    if not paths.CALIB.is_file():
        raise SystemExit(f"falta {paths.CALIB}. Corre primero sin flags o con --hover.")
    park.require_serial(PORT)
    old = dict(np.load(paths.CALIB))
    tips = np.asarray(old["tips"], dtype=np.float64).copy()
    model, data = motion.load()
    pitch_world = np.deg2rad(92.3)
    roll = np.deg2rad(-125.0)
    closed = motion._hold_qpos(model)

    robot = SO101Follower(
        SO101FollowerConfig(
            port=PORT,
            id=ROBOT_ID,
            disable_torque_on_disconnect=False,
            position_p_coefficient=SERVO_P,
        )
    )
    robot.connect()
    try:
        print("Jog Z con torque activo: 's' baja 2 mm | 'w' sube 2 mm | Enter guarda | 'q' cancela")
        for idx, label in enumerate(CORNERS):
            x, y = float(tips[idx, 0]), float(tips[idx, 1])
            z = float(tips[idx, 2]) + 0.020
            while True:
                q = motion._solve_point(
                    model, data, np.array([x, y, z]), pitch_world, roll, closed
                )
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                _move_smooth(robot, motion.action_dict(model, data), seconds=0.45)
                obs = robot.get_observation()
                tip = tip_from_obs(model, data, obs)
                cmd = input(f"  {label} z_cmd={z * 1000:.1f}mm pad_z={tip[2] * 1000:.1f}mm [s/w/Enter/q]: ").strip().lower()
                if cmd == "q":
                    raise SystemExit("calibracion Z cancelada")
                if cmd == "s":
                    z -= 0.002
                elif cmd == "w":
                    z += 0.002
                elif cmd == "":
                    tips[idx, 2] = float(tip[2])
                    print(f"    guardado {label}: z={tip[2] * 1000:.1f} mm")
                    break
        _move_smooth(robot, {f"{name}.pos": float(park.REST[name]) for name in JOINTS})
    finally:
        if robot.is_connected:
            robot.disconnect()

    old["tips"] = tips
    np.savez(paths.CALIB, **old)
    np.savez(paths.TIPS, tips=tips)
    print(f"guardado Z de contacto en {paths.CALIB}: {[round(v * 1000, 1) for v in tips[:, 2]]} mm")


def calibrate_zero_pose() -> None:
    """Record per-joint offsets between the physical CAD zero pose and LeRobot degrees."""
    park.require_serial(PORT)
    robot = SO101Follower(
        SO101FollowerConfig(port=PORT, id=ROBOT_ID, disable_torque_on_disconnect=False)
    )
    robot.bus.connect()
    try:
        print("Sujeta el brazo. Enter suelta los servos para ponerlo en la pose cero del CAD")
        print("(base centrada, brazo superior vertical, antebrazo horizontal, muñeca recta).")
        input("Enter suelta los servos... ")
        robot.bus.disable_torque(num_retry=5)
        input("Sostén la pose cero del CAD y pulsa Enter para guardar... ")
        present = robot.bus.sync_read("Present_Position")
    finally:
        if robot.bus.is_connected:
            robot.bus.disconnect(disable_torque=True)

    offsets = {name: round(-float(present[name]), 3) for name in JOINTS[:-1]}
    profile = json.loads(paths.PROFILE.read_text(encoding="utf-8")) if paths.PROFILE.is_file() else {}
    profile["joint_offsets_deg"] = offsets
    paths.PROFILE.parent.mkdir(parents=True, exist_ok=True)
    paths.PROFILE.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"guardado {paths.PROFILE}: {offsets}")


def _retip_saved() -> np.ndarray:
    """Manual-pass tips recomputed from saved joints, so a newer robot_profile.json applies."""
    saved = np.load(paths.TIPS)
    if "joints" not in saved.files:
        return saved["tips"]
    model, data = motion.load()
    return np.array(
        [
            tip_from_obs(model, data, {f"{name}.pos": float(value) for name, value in zip(JOINTS, row)})
            for row in saved["joints"]
        ],
        dtype=np.float64,
    )


def main() -> None:
    """Run full calib, --clicks, --hover (torque-on camera-robot fit), --touch-z, or --zero-pose."""
    if "--zero-pose" in sys.argv:
        calibrate_zero_pose()
        return
    if "--touch-z" in sys.argv:
        calibrate_touch_z()
        return
    if "--hover" in sys.argv:
        calibrate_hover()
        return
    only_clicks = "--clicks" in sys.argv
    if only_clicks:
        if not paths.TIPS.is_file():
            raise SystemExit(f"falta {paths.TIPS}. Corre sin --clicks para tocar las esquinas.")
        tips = _retip_saved()
        print(f"tips cargados {tips.shape}")
        finish(tips)
        return
    tips = record_tips()
    finish(tips)


if __name__ == "__main__":
    main()
