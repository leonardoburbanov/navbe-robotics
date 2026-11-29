"""Calibrate the fixed overhead camera to the follower table plane.

Phase 1 — touch the four paper corners with the tip (servos free).
Phase 2 — click those same four corners on the photo in pygame.

Tips are saved after phase 1, so you can rerun only the clicks:
  uv run python p23_calibrar.py --clicks
"""

import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
import pygame

import p8_mirar

try:
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

XML = Path(__file__).resolve().parent / "Simulation" / "SO101" / "scene.xml"
OUT = Path(__file__).resolve().parent / "data" / "table_calib.npz"
TIPS_FILE = Path(__file__).resolve().parent / "data" / "table_tips.npz"
SHOT = Path(__file__).resolve().parent / "p23_calib.jpg"
PORT = "COM4"
ROBOT_ID = "follower"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CORNERS = [
    "1/4 cerca-izquierda",
    "2/4 cerca-derecha",
    "3/4 lejos-derecha",
    "4/4 lejos-izquierda",
]


def tip_from_obs(model: mujoco.MjModel, data: mujoco.MjData, obs: dict) -> np.ndarray:
    """Forward-kinematics tip from the follower joint reading."""
    for name in JOINTS[:-1]:
        data.qpos[model.joint(name).qposadr.item()] = np.deg2rad(float(obs[f"{name}.pos"]))
    low, high = model.jnt_range[model.joint("gripper").id]
    data.qpos[model.joint("gripper").qposadr.item()] = low + float(obs["gripper.pos"]) / 100.0 * (high - low)
    mujoco.mj_forward(model, data)
    return data.site("gripperframe").xpos.copy()


def record_tips() -> np.ndarray:
    """Free the follower, save four tip poses, and grab one overhead photo."""
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    robot = SO101Follower(
        SO101FollowerConfig(port=PORT, id=ROBOT_ID, disable_torque_on_disconnect=False)
    )
    robot.bus.connect()
    tips: list[np.ndarray] = []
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
            print(f"  tip {np.round(tip, 4)}")
    finally:
        if robot.bus.is_connected:
            robot.bus.disconnect(disable_torque=True)

    cam = p8_mirar.open_cam(p8_mirar.INDEX)
    try:
        frame = p8_mirar.latest_frame(cam)
        for _ in range(20):
            frame = cam.read()
    finally:
        cam.disconnect()
    cv2.imwrite(str(SHOT), frame)
    tips_arr = np.array(tips, dtype=np.float64)
    TIPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(TIPS_FILE, tips=tips_arr)
    print(f"tips -> {TIPS_FILE}")
    print(f"foto -> {SHOT}")
    return tips_arr


def click_corners(frame_bgr: np.ndarray) -> np.ndarray:
    """Ask for four pixel clicks on the overhead photo, same corner order.

    z = undo last click. q = cancel.
    """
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
    if not SHOT.is_file():
        raise SystemExit(f"falta la foto {SHOT.name}. Corre sin --clicks primero.")
    frame = cv2.imread(str(SHOT))
    if frame is None:
        raise SystemExit(f"no pude leer {SHOT}")
    print(f"Abre la ventana pygame. Clic las 4 esquinas en orden:")
    for label in CORNERS:
        print(f"  {label}")
    pixels = click_corners(frame)
    robot_xy = tips[:, :2].astype(np.float64)
    homography, mask = cv2.findHomography(pixels, robot_xy, method=0)
    if homography is None:
        raise RuntimeError("no salio la homografia")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUT,
        pixels=pixels,
        tips=tips,
        robot_xy=robot_xy,
        H=homography,
        inliers=mask,
    )
    check = cv2.perspectiveTransform(pixels.reshape(1, -1, 2), homography).reshape(-1, 2)
    err = np.linalg.norm(check - robot_xy, axis=1)
    print(f"guardado {OUT}")
    print(f"error_xy_m={np.round(err, 4)}")


def main() -> None:
    """Run both phases, or only the pygame clicks with --clicks."""
    only_clicks = "--clicks" in sys.argv
    if only_clicks:
        if not TIPS_FILE.is_file():
            raise SystemExit(f"falta {TIPS_FILE}. Corre sin --clicks para tocar las esquinas.")
        tips = np.load(TIPS_FILE)["tips"]
        print(f"tips cargados {tips.shape}")
        finish(tips)
        return
    tips = record_tips()
    finish(tips)


if __name__ == "__main__":
    main()
