"""Calibrate the fixed overhead camera to the follower table plane.

Phase 1 — touch the four paper corners with the tip (servos free).
Phase 2 — click those same four corners on the photo in pygame.

Tips are saved after phase 1, so you can rerun only the clicks:
  uv run python -m so101.calibrate --clicks
"""

from __future__ import annotations

import sys

import cv2
import mujoco
import numpy as np
import pygame

from so101 import motion
from so101 import park
from so101 import paths
from so101 import see

try:
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT = "COM4"
ROBOT_ID = "follower"
JOINTS = motion.JOINTS
CORNERS = [
    "1/4 cerca-izquierda",
    "2/4 cerca-derecha",
    "3/4 lejos-derecha",
    "4/4 lejos-izquierda",
]


def tip_from_obs(model: mujoco.MjModel, data: mujoco.MjData, obs: dict) -> np.ndarray:
    """Forward-kinematics tip from the follower joint reading."""
    motion.apply_action(model, data, {f"{name}.pos": float(obs[f"{name}.pos"]) for name in JOINTS})
    return data.site("gripperframe").xpos.copy()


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


def main() -> None:
    """Run both phases, or only the pygame clicks with --clicks."""
    only_clicks = "--clicks" in sys.argv
    if only_clicks:
        if not paths.TIPS.is_file():
            raise SystemExit(f"falta {paths.TIPS}. Corre sin --clicks para tocar las esquinas.")
        tips = np.load(paths.TIPS)["tips"]
        print(f"tips cargados {tips.shape}")
        finish(tips)
        return
    tips = record_tips()
    finish(tips)


if __name__ == "__main__":
    main()
