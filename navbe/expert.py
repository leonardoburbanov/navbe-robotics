"""Scripted pick-and-place used to generate demonstrations in simulation.

Unlike motion.track (which drives the real arm from a taught grasp), this aims the
finger pads at the marker and needs nothing from data/, so a seed fully reproduces it.

The wrist angle is a continuous function of where the marker is. The marker looks the
same turned 180 degrees, so two grasps work; a policy trained on a mix of both learns
their average, which grasps nothing.
"""

from __future__ import annotations

import mujoco
import numpy as np

from navbe import motion

PITCH = np.deg2rad(90.0)  # lift + elbow + wrist_flex: fingers pointing straight down
OPEN_PCT = 40.0  # wide enough to clear the barrel without the jaw sweeping the table
# ponytail: tuned in sim over 30 seeds. Clearance between the fixed pad and the barrel on the way down.
CLEARANCE_M = 0.0015
ROLLS = 181
ROLL_WINDOW = np.deg2rad(50.0)  # half-width searched around the one branch we always take


def plan(model: mujoco.MjModel, data: mujoco.MjData) -> list[dict[str, float]]:
    """Joint trajectory from rest, to the marker, to the sheet, and back. Moves data while solving.

    Raises RuntimeError when the marker is out of reach.
    """
    grip_i = model.joint("gripper").qposadr.item()
    roll_i = model.joint("wrist_roll").qposadr.item()
    q_rest = motion._parked_qpos(model, data)
    marker = data.geom("marker").xpos.copy()
    narrow = data.geom("marker").xmat.reshape(3, 3)[:, 0].copy()
    # Same marker either way round: always take the direction pointing away from the robot (+x).
    if narrow[0] < 0:
        narrow = -narrow
    long_side = np.array([-narrow[1], narrow[0], 0.0])
    paper = data.geom("paper").xpos.copy()
    opened = motion._grip_qpos(model, OPEN_PCT)
    closed = motion._hold_qpos(model)

    _solve_grasp(model, data, marker, narrow)
    data.qpos[grip_i] = opened
    mujoco.mj_forward(model, data)
    tip = data.site("gripperframe").xpos.copy()
    roll = float(data.qpos[roll_i])
    q_pick_open = data.qpos.copy()
    q_pick_closed = q_pick_open.copy()
    q_pick_closed[grip_i] = closed

    def at(xyz, grip, wrist=roll) -> np.ndarray:
        return motion._solve_point(model, data, np.asarray(xyz), PITCH, wrist, grip)

    above = at(tip + [0.0, 0.0, 0.025], opened)
    hover = at(tip + [0.0, 0.0, 0.06], opened)
    lift = at(tip + [0.0, 0.0, 0.07], closed)

    # Marker pose relative to the gripper body, to predict where a given arm pose puts it.
    data.qpos[:] = q_pick_closed
    mujoco.mj_forward(model, data)
    rot = data.body("gripper").xmat.reshape(3, 3)
    rel_pos = rot.T @ (marker - data.body("gripper").xpos)
    rel_long = rot.T @ long_side

    # Place it centred, long side along the sheet's long side (x).
    target = paper[:2].copy()
    wrist = roll
    low, high = model.jnt_range[model.joint("wrist_roll").id]
    for _ in range(4):
        place = at([target[0], target[1], tip[2] + 0.006], closed, wrist)
        scores = []
        for candidate in np.linspace(low, high, ROLLS):
            data.qpos[:] = place
            data.qpos[roll_i] = candidate
            mujoco.mj_forward(model, data)
            # Signed, not abs(): of the two aligned wrist angles, always the same one.
            scores.append((float((data.body("gripper").xmat.reshape(3, 3) @ rel_long)[0]), candidate))
        wrist = max(scores)[1]
        data.qpos[:] = place
        data.qpos[roll_i] = wrist
        mujoco.mj_forward(model, data)
        landing = data.body("gripper").xpos + data.body("gripper").xmat.reshape(3, 3) @ rel_pos
        target += paper[:2] - landing[:2]
    place = at([target[0], target[1], tip[2] + 0.006], closed, wrist)
    cruise = at([target[0], target[1], tip[2] + 0.06], closed, wrist)
    place_open = place.copy()
    place_open[grip_i] = opened
    retreat = cruise.copy()
    retreat[grip_i] = opened

    frames: list[dict[str, float]] = []
    for start, end, seconds in [
        (q_rest, hover, 1.6), (hover, above, 0.8), (above, q_pick_open, 1.4),
        (q_pick_open, q_pick_closed, 1.6), (q_pick_closed, q_pick_closed, 0.5),
        (q_pick_closed, lift, 1.5), (lift, cruise, 1.4), (cruise, place, 1.2),
        (place, place_open, 0.6), (place_open, retreat, 0.9), (retreat, q_rest, 1.6),
    ]:
        motion._ease(model, data, start, end, seconds, frames)
    return frames


def _solve_grasp(model: mujoco.MjModel, data: mujoco.MjData, marker: np.ndarray, narrow: np.ndarray) -> None:
    """Put the fixed pad beside the barrel with the jaw closing across its narrow side."""
    roll_i = model.joint("wrist_roll").qposadr.item()
    low, high = model.jnt_range[model.joint("wrist_roll").id]
    standoff = float(model.geom("marker_barrel").size[0] + model.geom("pad_fixed").size[0]) + CLEARANCE_M
    data.qpos[model.joint("wrist_flex").qposadr.item()] = 0.5
    if not motion.reach(model, data, marker + [0.0, 0.0, 0.03], PITCH, tol=0.004):
        raise RuntimeError("el marcador está fuera de alcance")
    # Marker angle as seen from the base; the wrist follows it.
    relative = np.arctan2(narrow[1], narrow[0]) - np.arctan2(marker[1], marker[0])
    window = np.clip([relative - ROLL_WINDOW, relative + ROLL_WINDOW], low, high)
    # Wrist roll and position depend on each other; a few rounds converge.
    for _ in range(4):
        scores = []
        for candidate in np.linspace(*window, ROLLS):
            data.qpos[roll_i] = candidate
            fixed, jaw = _closed_pads(model, data)
            across = (jaw - fixed)[:2]
            across /= np.linalg.norm(across)
            scores.append((abs(float(across @ narrow[:2])), candidate))
        data.qpos[roll_i] = max(scores)[1]
        fixed, jaw = _closed_pads(model, data)
        closing = jaw - fixed
        closing[2] = 0.0
        closing /= np.linalg.norm(closing)
        tip_goal = data.site("gripperframe").xpos + (marker - standoff * closing - fixed)
        if not motion.reach(model, data, tip_goal, PITCH, tol=0.0015):
            raise RuntimeError("el marcador está fuera de alcance")


def _closed_pads(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
    """World position of the fixed pad and of the jaw pad when the sim jaw is shut."""
    grip_i = model.joint("gripper").qposadr.item()
    saved = float(data.qpos[grip_i])
    data.qpos[grip_i] = motion.GRIP_SIM_LOW
    mujoco.mj_forward(model, data)
    pads = data.geom("pad_fixed").xpos.copy(), data.geom("pad_jaw").xpos.copy()
    data.qpos[grip_i] = saved
    mujoco.mj_forward(model, data)
    return pads
