"""Copy the marker's place on the sheet from one overhead photo into the sim."""

import time
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np

import p8_mirar

XML = Path(__file__).resolve().parent / "Simulation" / "SO101" / "scene.xml"
SHOT = Path(__file__).resolve().parent / "p16_mapa.jpg"
CALIB = Path(__file__).resolve().parent / "data" / "table_calib.npz"


def find_layout(frame_bgr: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Find the sheet and the marker in one overhead photo.

    Returns nx, ny of the marker on the sheet (0 is the middle, 1 is the edge),
    the yaw that puts the marker's long side at the same angle, and the frame
    with both boxes drawn.

    ponytail: minAreaRect, no perspective. Holds while the camera looks straight
    down. A 4-point homography is the upgrade if the corners start to drift.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    paper = _paper_rect(hsv)
    marker = _marker_rect(hsv)
    (cx, cy), (width, height), paper_deg = paper
    theta = np.deg2rad(paper_deg)
    axis_x = np.array([np.cos(theta), np.sin(theta)])
    axis_y = np.array([-np.sin(theta), np.cos(theta)])
    delta = np.array(marker[0]) - np.array([cx, cy])
    nx = float(delta @ axis_x / (width / 2.0))
    ny = float(delta @ axis_y / (height / 2.0))
    relative = (_long_deg(marker) - paper_deg + 90.0) % 180.0 - 90.0
    yaw = float(np.deg2rad(relative - 90.0))
    drawn = frame_bgr.copy()
    cv2.drawContours(drawn, [cv2.boxPoints(paper).astype(np.int32)], 0, (0, 255, 0), 2)
    cv2.drawContours(drawn, [cv2.boxPoints(marker).astype(np.int32)], 0, (0, 0, 255), 2)
    return nx, ny, yaw, drawn


def load_calib(path: Path = CALIB) -> np.lib.npyio.NpzFile:
    """Load the table homography from p23_calibrar."""
    if not path.is_file():
        raise FileNotFoundError(f"falta {path}. Corre uv run python p23_calibrar.py")
    return np.load(path)


def pixel_to_xy(homography: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """Map image pixels (N,2) to robot XY meters on the table."""
    pts = np.asarray(pixels, dtype=np.float64).reshape(1, -1, 2)
    return cv2.perspectiveTransform(pts, homography).reshape(-1, 2)


def put_calibrated(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    frame_bgr: np.ndarray,
    calib: np.lib.npyio.NpzFile | None = None,
) -> dict:
    """Place paper and marker from the fixed-camera calib + one photo.

    Paper pose comes from the four touched corners. Marker XY comes from the
    yellow blob through the homography.
    """
    if calib is None:
        calib = load_calib()
    corners = np.asarray(calib["robot_xy"], dtype=np.float64)
    paper_xy = corners.mean(axis=0)
    half = 0.5 * (corners.max(axis=0) - corners.min(axis=0))
    z_table = float(np.mean(calib["tips"][:, 2]))
    model.body("paper").pos[:] = [float(paper_xy[0]), float(paper_xy[1]), z_table]
    # Real table is below the sim floor (z=0). Drop the plane so the marker is not ejected.
    model.geom_pos[model.geom("floor").id, 2] = z_table - 0.002
    model.geom("paper").size[0] = float(max(half[0], 0.04))
    model.geom("paper").size[1] = float(max(half[1], 0.04))
    hit = model.geom("paper_hit").id
    model.geom_size[hit, 0] = model.geom("paper").size[0]
    model.geom_size[hit, 1] = model.geom("paper").size[1]
    mujoco.mj_forward(model, data)

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    marker = _marker_rect(hsv)
    (cx, cy), (width, height), _ = marker
    long_deg = _long_deg(marker)
    theta = np.deg2rad(long_deg)
    # Two points along the long side -> robot yaw.
    extent = 0.5 * max(width, height)
    p0 = np.array([cx - extent * np.cos(theta), cy - extent * np.sin(theta)])
    p1 = np.array([cx + extent * np.cos(theta), cy + extent * np.sin(theta)])
    xy = pixel_to_xy(calib["H"], np.vstack([p0, p1, [cx, cy]]))
    yaw = float(np.arctan2(xy[1, 1] - xy[0, 1], xy[1, 0] - xy[0, 0]))
    # Marker box long side is local +Y in the default geom.
    yaw = yaw - np.pi / 2.0
    # Real marker is at least 2.7 x 11.7 cm; grow the sim box if the photo is larger.
    box_xy = pixel_to_xy(calib["H"], cv2.boxPoints(marker))
    half_x = 0.5 * float(np.linalg.norm(box_xy[0] - box_xy[1]))
    half_y = 0.5 * float(np.linalg.norm(box_xy[1] - box_xy[2]))
    short_half, long_half = sorted((half_x, half_y))
    model.geom("marker").size[0] = max(0.0135, short_half)
    model.geom("marker").size[1] = max(0.0585, long_half)
    z = z_table + float(model.geom("marker").size[2])
    free = model.joint("marker_free").qposadr.item()
    data.qpos[free : free + 7] = [
        float(xy[2, 0]),
        float(xy[2, 1]),
        z,
        np.cos(yaw / 2.0),
        0.0,
        0.0,
        np.sin(yaw / 2.0),
    ]
    dof = model.joint("marker_free").dofadr.item()
    data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(model, data)
    drawn = frame_bgr.copy()
    cv2.drawContours(drawn, [cv2.boxPoints(marker).astype(np.int32)], 0, (0, 0, 255), 2)
    for px, py in calib["pixels"]:
        cv2.circle(drawn, (int(px), int(py)), 5, (0, 255, 0), -1)
    return {
        "marker_xy": [float(xy[2, 0]), float(xy[2, 1])],
        "paper_xy": [float(paper_xy[0]), float(paper_xy[1])],
        "yaw_deg": float(np.degrees(yaw)),
        "drawn": drawn,
    }


def put(model: mujoco.MjModel, data: mujoco.MjData, nx: float, ny: float, yaw: float) -> None:
    """Lay the sim marker on the virtual sheet at the photo's relative spot.

    The sheet stays where the arm can reach. This photo has no arm in it, so
    it cannot say where the sheet sits relative to the base.
    """
    mujoco.mj_forward(model, data)
    paper = data.geom("paper").xpos
    half = model.geom("paper").size
    z = paper[2] + half[2] + model.geom("marker").size[2]
    # Overhead camera: image x grows with sim +X, image y grows down, sim +Y is up.
    yaw = -yaw
    free = model.joint("marker_free").qposadr.item()
    data.qpos[free : free + 7] = [
        paper[0] + nx * half[0],
        paper[1] - ny * half[1],
        z,
        np.cos(yaw / 2.0),
        0.0,
        0.0,
        np.sin(yaw / 2.0),
    ]
    dof = model.joint("marker_free").dofadr.item()
    data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(model, data)


def main() -> None:
    """Grab one overhead frame, move the sim marker, and show the scene."""
    cam = p8_mirar.open_cam(p8_mirar.INDEX)
    try:
        frame = p8_mirar.latest_frame(cam)
    finally:
        cam.disconnect()
    nx, ny, yaw, drawn = find_layout(frame)
    cv2.imwrite(str(SHOT), drawn)
    print(f"nx={nx:.2f} ny={ny:.2f} yaw_deg={np.degrees(yaw):.0f} shot={SHOT.name}")
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    put(model, data, nx, ny, yaw)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(1.0 / 30.0)


def _paper_rect(hsv: np.ndarray) -> cv2.typing.RotatedRect:
    """Largest cool-white region, plus any piece the marker split off."""
    hue, sat, val = cv2.split(hsv)
    mask = ((hue >= 80) & (hue <= 120) & (sat <= 70) & (val >= 110)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 3000]
    if not contours:
        raise RuntimeError("no veo la hoja blanca")
    contours.sort(key=cv2.contourArea, reverse=True)
    kept = [contours[0]]
    for contour in contours[1:]:
        if _gap(contour, kept) < 80:
            kept.append(contour)
    return cv2.minAreaRect(cv2.convexHull(np.vstack(kept)))


def _marker_rect(hsv: np.ndarray) -> cv2.typing.RotatedRect:
    """Largest yellow body, plus whole blue caps that touch that yellow.

    The sheet reads as pale blue, so only saturated blue near the yellow body
    counts as a cap; each matching contour is kept whole so the ends are not cut.
    """
    hue, sat, val = cv2.split(hsv)
    yellow = ((hue >= 18) & (hue <= 45) & (sat >= 80) & (val >= 150)).astype(np.uint8) * 255
    blue = ((hue >= 90) & (hue <= 140) & (sat >= 90) & (val >= 50)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    near = cv2.dilate(yellow, kernel, iterations=2)
    blue_contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    caps = np.zeros_like(yellow)
    for contour in blue_contours:
        if cv2.contourArea(contour) >= 4000:
            continue
        if np.any(near[contour[:, 0, 1], contour[:, 0, 0]] > 0):
            cv2.drawContours(caps, [contour], 0, 255, -1)
    mask = cv2.morphologyEx(yellow | caps, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) > 400]
    if not contours:
        raise RuntimeError("no veo el marcador amarillo")
    return cv2.minAreaRect(max(contours, key=cv2.contourArea))


def _long_deg(rect: cv2.typing.RotatedRect) -> float:
    """Angle of the long side of a minAreaRect, in degrees."""
    (_, _), (width, height), angle = rect
    return angle if width >= height else angle + 90.0


def _gap(contour: np.ndarray, kept: list[np.ndarray]) -> float:
    """Pixel gap between a contour's box and the nearest kept box."""
    x, y, w, h = cv2.boundingRect(contour)
    best = 1e9
    for other in kept:
        ox, oy, ow, oh = cv2.boundingRect(other)
        dx = max(ox - (x + w), x - (ox + ow), 0)
        dy = max(oy - (y + h), y - (oy + oh), 0)
        best = min(best, (dx * dx + dy * dy) ** 0.5)
    return best


if __name__ == "__main__":
    main()
