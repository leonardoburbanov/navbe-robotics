"""One dataset for every source: round trip, validation, labels and migration."""

import json

import numpy as np
import pytest

from navbe import dataset, migrate, paths, policy

N = 40
ACTIONS = np.tile(np.linspace(0.0, 20.0, N, dtype=np.float32)[:, None], (1, 6))
POSE = {"x": 0.2, "y": 0.1, "yaw_deg": 90.0}


def _add(episode_id: str, source: str = "synth", success: bool | None = True, **kw) -> None:
    dataset.add_episode(episode_id, source, ACTIONS + 1, ACTIONS, POSE, success, **kw)


def test_round_trip_into_policy_layout() -> None:
    _add("a", seed=7)
    (episode,) = dataset.load(("synth",))
    assert episode["seed"] == 7
    x, y = policy._pack_episode(episode)
    assert x.shape == (N, 11) and y.shape == (N, 6)
    np.testing.assert_allclose(x[0], [*(ACTIONS[0] + 1), 0.2, 0.1, 1.0, 0.0, 0.0], atol=1e-6)
    assert x[-1, -1] == 1.0
    np.testing.assert_array_equal(y, ACTIONS)


def test_lerobot_can_open_it() -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    _add("a")
    _add("b")
    ds = LeRobotDataset(dataset.REPO_ID, root=paths.DATASET)
    assert (ds.num_episodes, ds.num_frames) == (2, 2 * N)


def test_only_successful_or_approved_episodes_are_imitated() -> None:
    _add("ok")
    _add("failed", success=False)
    _add("unjudged", source="arena", success=None)
    assert [e["id"] for e in dataset.load(("synth", "arena"))] == ["ok"]
    assert dataset.set_approved("unjudged", True)
    assert dataset.set_approved("ok", False)
    assert [e["id"] for e in dataset.load(("synth", "arena"))] == ["unjudged"]
    assert not dataset.set_approved("missing", True)
    assert policy.list_real_episodes() == (1, N)


@pytest.mark.parametrize(
    ("break_it", "reason"),
    [
        (lambda a: a[:10], "muy corto"),
        (lambda a: np.where(a == a[3, 0], np.nan, a), "NaN"),
        (lambda a: a + 90 * np.outer(np.arange(N) >= 20, [1, 0, 0, 0, 0, 0]), "salto"),
        (lambda a: a + 200, "fuera de"),
    ],
)
def test_broken_recordings_are_rejected(break_it, reason: str) -> None:
    bad = break_it(ACTIONS.copy())
    with pytest.raises(dataset.InvalidEpisode, match=reason):
        dataset.add_episode("bad", "synth", bad, bad, POSE, True)
    assert dataset.labels() == {}


def test_migration_imports_old_folders_once() -> None:
    old = paths.SYNTH / "20261209-sim1-ep1"
    old.mkdir(parents=True)
    (old / "meta.json").write_text(json.dumps({"marker_pose": POSE, "success": True}))
    np.savez(old / "joints.npz", joints=ACTIONS)
    trial = paths.TRIALS / "20261129-054220"
    trial.mkdir(parents=True)
    (trial / "meta.json").write_text(json.dumps({"marker_xy": [0.2, 0.1], "approved": True}))
    np.savez(trial / "joints.npz", joints=ACTIONS)

    migrate.main()
    migrate.main()

    known = dataset.labels()
    assert known["synth-20261209-sim1-ep1"]["source"] == "synth_v0"
    assert known["20261129-054220"]["source"] == "arena"
    (arena,) = dataset.load(("arena",))
    np.testing.assert_array_equal(arena["obs"][1:], ACTIONS[:-1])
    assert dataset.load(("synth",)) == []
