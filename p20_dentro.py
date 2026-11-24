"""Map the real marker, tell the VLM that pose, and put the marker inside the sheet."""

import json
import os
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import p8_mirar
import p12_agarrar as kin
import p13_pellizcar as pinch
import p16_mapear as mapped
import p17_alinear as wrist
import p18_llevar as carry


def pose_text(model: mujoco.MjModel, data: mujoco.MjData) -> str:
    """Describe the marker's place on the virtual sheet."""
    paper = data.geom("paper").xpos
    half = model.geom("paper").size
    marker = data.geom("marker").xpos
    nx = (marker[0] - paper[0]) / half[0]
    ny = (marker[1] - paper[1]) / half[1]
    long_axis = data.geom("marker").xmat.reshape(3, 3)[:, 1]
    yaw = float(np.degrees(np.arctan2(long_axis[1], long_axis[0])))
    inside = carry._covered(model, data)
    return f"nx={nx:.2f} ny={ny:.2f} long_axis_deg={yaw:.0f} whole_marker_inside={str(inside).lower()}"


def main() -> None:
    """Read the real overhead camera, ask the VLM, and play the put-inside motion."""
    p8_mirar.load_env(Path(__file__).resolve().parent / ".env")
    if not os.environ.get("OPENROUTER_API_KEY"):
        raise SystemExit("Falta OPENROUTER_API_KEY en .env.")
    cam = p8_mirar.open_cam(p8_mirar.INDEX)
    try:
        frame = p8_mirar.latest_frame(cam)
    finally:
        cam.disconnect()
    model, data = kin.load()
    nx, ny, yaw, _ = mapped.find_layout(frame)
    mapped.put(model, data, nx, ny, yaw)
    context = pose_text(model, data)
    choice = p8_mirar.decide(p8_mirar.jpeg_b64(frame), context)
    print(json.dumps({"map": context, **choice}, ensure_ascii=False, indent=2))
    if choice["task"] != p8_mirar.PUT_INSIDE:
        _show(model, data)
        return
    wrist.align(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:

        def draw() -> None:
            viewer.sync()
            time.sleep(kin.DT)

        pinch.pinch(model, data, draw)
        carry._drop(model, data, carry._target(model, data, False), draw)
        assert carry._covered(model, data), "el marcador no quedo sobre el papel"
        while viewer.is_running():
            viewer.sync()
            time.sleep(kin.DT)


def _show(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Leave the mapped scene still. The marker is already inside the sheet."""
    print("El marcador ya está dentro. No lo saco.")
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(kin.DT)


if __name__ == "__main__":
    main()
