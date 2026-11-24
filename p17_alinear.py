"""Turn the wrist so the pads close across the mapped marker, then lift it."""

import json
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import p8_mirar
import p12_agarrar as kin
import p13_pellizcar as pinch
import p16_mapear as mapped

GRASP_POSE = Path(__file__).resolve().parent / "data" / "grasp_pose.json"


def align(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Set wrist_roll so the pads squeeze the marker's narrow side.

    ponytail: tries a roll every 15 degrees and drops any roll that puts a pad
    through the floor. A contact-aware grasp planner is the upgrade.
    """
    saved = data.qpos.copy()
    short = data.geom("marker").xmat.reshape(3, 3)[:, 0].copy()
    short[2] = 0.0
    short /= np.linalg.norm(short)
    marker = data.geom("marker").xpos.copy()
    roll = model.joint("wrist_roll").qposadr.item()
    low, high = model.jnt_range[model.joint("wrist_roll").id]
    best_roll = float(saved[roll])
    best = -1.0
    for deg in range(-90, 91, 15):
        data.qpos[:] = saved
        data.qvel[:] = 0.0
        data.qpos[roll] = float(np.clip(np.deg2rad(deg), low, high))
        mujoco.mj_forward(model, data)
        try:
            kin._go(model, data, marker + np.array([0.0, 0.0, -0.01]), lambda: None)
        except RuntimeError:
            continue
        score = _pad_score(model, data, marker, short)
        if score > best:
            best = score
            best_roll = float(data.qpos[roll])
    if best < 0.5:
        raise RuntimeError("la pinza no puede cruzar el marcador")
    data.qpos[:] = saved
    data.qvel[:] = 0.0
    data.qpos[roll] = best_roll
    mujoco.mj_forward(model, data)


def main() -> None:
    """Read the overhead camera, copy the marker, align the wrist, and lift."""
    cam = p8_mirar.open_cam(p8_mirar.INDEX)
    try:
        frame = p8_mirar.latest_frame(cam)
    finally:
        cam.disconnect()
    nx, ny, yaw, _ = mapped.find_layout(frame)
    model, data = kin.load()
    mapped.put(model, data, nx, ny, yaw)
    align(model, data)
    roll = model.joint("wrist_roll").qposadr.item()
    print(f"nx={nx:.2f} ny={ny:.2f} roll_deg={np.degrees(data.qpos[roll]):.0f}")
    with mujoco.viewer.launch_passive(model, data) as viewer:

        def draw() -> None:
            viewer.sync()
            time.sleep(kin.DT)

        pinch.pinch(model, data, draw)
        while viewer.is_running():
            viewer.sync()
            time.sleep(kin.DT)


def posture(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Pose the arm for a vertical pinch on the mapped marker.

    A leader teleop save (data/grasp_pose.json) seeds the whole arm: flex stays
    near rest (~73°) and roll near -125° tips the jaw straight down. Without a
    save, fall back to a flex/roll grid.
    """
    grip = model.joint("gripper")
    data.qpos[grip.qposadr.item()] = model.jnt_range[grip.id][1]
    mujoco.mj_forward(model, data)
    short = data.geom("marker").xmat.reshape(3, 3)[:, 0].copy()
    short[2] = 0.0
    short /= np.linalg.norm(short)
    marker = data.geom("marker").xpos.copy()
    if _from_teleop(model, data, marker, short):
        return
    _from_grid(model, data, marker, short)


def _from_teleop(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    marker: np.ndarray,
    short: np.ndarray,
) -> bool:
    """Seed joints from the leader save and slide the tip onto the marker."""
    pose = _load_pose(GRASP_POSE)
    if pose is None:
        return False
    _apply_pose(model, data, pose)
    flex = float(data.qpos[model.joint("wrist_flex").qposadr.item()])
    side = _outer_side(model, data, marker)
    for height in (0.0, 0.005):
        _apply_pose(model, data, pose)
        if not _reach(model, data, side + np.array([0.0, 0.0, height]), flex):
            continue
        if _pad_score(model, data, marker, short) >= 0.7:
            data.qpos[model.joint("gripper").qposadr.item()] = model.jnt_range[
                model.joint("gripper").id
            ][1]
            mujoco.mj_forward(model, data)
            return True
    return False


def _from_grid(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    marker: np.ndarray,
    short: np.ndarray,
) -> None:
    """Grid flex and roll when no teleop seed is available."""
    saved = data.qpos.copy()
    roll = model.joint("wrist_roll").qposadr.item()
    low, high = model.jnt_range[model.joint("wrist_roll").id]
    flex_i = model.joint("wrist_flex").qposadr.item()
    picks: list[tuple[float, float, np.ndarray]] = []
    for flex_deg in range(-80, 81, 10):
        flex = float(np.clip(np.deg2rad(flex_deg), -np.deg2rad(85.9), np.deg2rad(85.9)))
        for height in (0.0, 0.02):
            data.qpos[:] = saved
            data.qvel[:] = 0.0
            data.qpos[flex_i] = flex
            mujoco.mj_forward(model, data)
            if not _reach(model, data, marker + np.array([0.0, 0.0, height]), flex):
                continue
            arrived = data.qpos.copy()
            for roll_deg in range(-150, 151, 15):
                data.qpos[:] = arrived
                data.qpos[roll] = float(np.clip(np.deg2rad(roll_deg), low, high))
                mujoco.mj_forward(model, data)
                open_pose = data.qpos.copy()
                score = _pad_score(model, data, marker, short)
                if score >= 0.7:
                    picks.append((flex, score, open_pose))
    if not picks:
        raise RuntimeError("la pinza no puede cruzar el marcador")
    picks.sort(key=lambda item: (-item[0], -item[1]))
    data.qpos[:] = picks[0][2]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _outer_side(model: mujoco.MjModel, data: mujoco.MjData, marker: np.ndarray) -> np.ndarray:
    """Flank of the marker away from the sheet. The jaws close onto it from there."""
    away = marker[:2] - data.geom("paper").xpos[:2]
    norm = float(np.linalg.norm(away))
    away = np.array([0.0, 1.0]) if norm < 1e-6 else away / norm
    goal = marker.copy()
    goal[:2] = goal[:2] + away * float(model.geom("marker").size[0])
    return goal


def _load_pose(path: Path) -> dict[str, float] | None:
    """Joint degrees from teleop, or None if the file is missing."""
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _apply_pose(model: mujoco.MjModel, data: mujoco.MjData, pose: dict[str, float]) -> None:
    """Write teleop degrees into qpos; gripper stays open for the approach."""
    for name, deg in pose.items():
        joint = model.joint(name)
        if name == "gripper":
            data.qpos[joint.qposadr.item()] = model.jnt_range[joint.id][1]
        else:
            data.qpos[joint.qposadr.item()] = float(np.deg2rad(deg))
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)


def _reach(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    goal: np.ndarray,
    flex: float,
    draw=None,
    max_step: float | None = None,
) -> bool:
    """Move the arm to a point while the wrist flex stays put."""
    arm_q, arm_dof, site = kin._arm(model)
    arm_j = np.array([model.joint(name).id for name in kin.ARM[:3]])
    limit = kin.MAX_STEP if max_step is None else max_step
    for _ in range(900):
        error = goal - data.site_xpos[site]
        if float(np.linalg.norm(error)) < 0.012:
            return True
        jacp = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, None, site)
        jacobian = jacp[:, arm_dof[:3]]
        step = np.clip(error, -kin.SPEED, kin.SPEED)
        dq = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + (kin.LAM**2) * np.eye(3), step)
        q = data.qpos[arm_q[:3]] + np.clip(dq * kin.DT, -limit, limit)
        low, high = model.jnt_range[arm_j].T
        data.qpos[arm_q[:3]] = np.clip(q, low, high)
        data.qpos[arm_q[3]] = flex
        mujoco.mj_forward(model, data)
        if draw is not None:
            draw()
    return False


def _pad_score(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    marker: np.ndarray,
    short: np.ndarray,
) -> float:
    """1 when the closed pads meet on the marker and squeeze its narrow side."""
    grip = model.joint("gripper").qposadr.item()
    saved = float(data.qpos[grip])
    data.qpos[grip] = model.jnt_range[model.joint("gripper").id][0]
    mujoco.mj_forward(model, data)
    fixed = data.geom("pad_fixed").xpos.copy()
    jaw = data.geom("pad_jaw").xpos.copy()
    data.qpos[grip] = saved
    mujoco.mj_forward(model, data)
    table = float(marker[2] - model.geom("marker").size[2])
    if fixed[2] < table - 0.004 or jaw[2] < table - 0.004:
        return 0.0
    # The tip sits on the outer flank, so the pads are not on the marker center.
    limit = float(model.geom("marker").size[0]) + 0.015
    if float(np.linalg.norm(0.5 * (fixed + jaw) - marker)) > limit:
        return 0.0
    span = jaw - fixed
    span[2] = 0.0
    span /= np.linalg.norm(span)
    return abs(float(span @ short))


if __name__ == "__main__":
    main()
