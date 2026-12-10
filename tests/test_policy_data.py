"""The three on-disk episode formats all load into the same (X, Y) layout."""

import json
from pathlib import Path

import numpy as np

from navbe import paths, policy

ACTIONS = np.arange(30, dtype=np.float32).reshape(5, 6)


def _episode(folder: Path, meta: dict, **arrays: np.ndarray) -> Path:
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    np.savez(folder / "joints.npz", **arrays)
    return folder


def test_synth_episode() -> None:
    folder = _episode(paths.SYNTH / "a", {"marker_pose": {"x": 0.2, "y": 0.1, "yaw_deg": 90}},
                      obs=ACTIONS + 1, actions=ACTIONS)
    x, y = policy._load_synth_or_demo_episode(folder, require_ok=False)
    assert x.shape == (5, 11) and y.shape == (5, 6)
    np.testing.assert_allclose(x[0], [*(ACTIONS[0] + 1), 0.2, 0.1, 1.0, 0.0, 0.0], atol=1e-6)
    assert x[-1, -1] == 1.0


def test_trial_episode_uses_previous_action_as_obs() -> None:
    folder = _episode(paths.TRIALS / "a", {"marker_xy": [0.2, 0.1], "approved": True}, joints=ACTIONS)
    x, y = policy._load_trial_episode(folder)
    np.testing.assert_array_equal(x[1:, :6], ACTIONS[:-1])
    np.testing.assert_array_equal(y, ACTIONS)


def test_rejected_trial_is_skipped() -> None:
    folder = _episode(paths.TRIALS / "a", {"marker_xy": [0.2, 0.1], "approved": False}, joints=ACTIONS)
    assert policy._load_trial_episode(folder) is None
    assert policy.list_real_episodes() == (0, 0)


def test_failed_synth_episode_is_not_imitated() -> None:
    folder = _episode(paths.SYNTH / "a", {"marker_pose": {"x": 0.2, "y": 0.1}, "success": False},
                      obs=ACTIONS, actions=ACTIONS)
    assert policy._load_synth_or_demo_episode(folder, require_ok=False) is None
