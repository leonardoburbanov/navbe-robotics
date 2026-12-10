"""Golden values recorded from navbe.motion before the refactor."""

import mujoco
import numpy as np
import pytest

from navbe import motion


def test_reach_golden() -> None:
    model, data = motion.load()
    goal = np.array([0.25, 0.05, 0.10])
    assert motion.reach(model, data, goal, 1.4, tol=0.002)
    arm_q, _, site = motion.arm_indices(model)
    assert np.linalg.norm(data.site_xpos[site] - goal) < 0.002
    np.testing.assert_allclose(data.qpos[arm_q], [-0.23187, 0.05284, -0.24460, 1.59176], atol=1e-3)


def test_track_golden() -> None:
    model, data = motion.load()
    frames, goals = motion.track(model, data)
    assert len(frames) == 393
    assert len(goals["segments"]) == len(motion.SEGMENT_NAMES)
    middle = [frames[196][f"{name}.pos"] for name in motion.JOINTS]
    np.testing.assert_allclose(middle, [-0.003, -6.827, 32.609, 44.219, 0.0, 10.0], atol=0.05)
    assert frames[0] == pytest.approx(frames[-1])  # starts and ends parked
    np.testing.assert_allclose(goals["pick_xy"], [0.2518, 0.0], atol=1e-3)
    np.testing.assert_allclose(goals["drop_xy"], [0.295, 0.012], atol=1e-3)


def test_action_units_round_trip() -> None:
    model, data = motion.load()
    action = {"shoulder_pan.pos": 10.0, "shoulder_lift.pos": -20.0, "elbow_flex.pos": 30.0,
              "wrist_flex.pos": 40.0, "wrist_roll.pos": -50.0, "gripper.pos": 65.0}
    motion.apply_action(model, data, action)
    mujoco.mj_forward(model, data)
    assert motion.action_dict(model, data) == pytest.approx(action)
