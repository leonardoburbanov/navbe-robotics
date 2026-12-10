"""Training leaves a reproducible run behind, and stale checkpoints are refused."""

import json

import numpy as np
import pytest
import torch

from navbe import dataset, experiments, paths, policy


def test_wilson_interval() -> None:
    low, high = experiments.wilson(81, 100)
    assert (round(low, 3), round(high, 3)) == (0.722, 0.875)
    assert experiments.wilson(0, 10)[0] == 0.0
    assert experiments.wilson(10, 10)[1] == pytest.approx(1.0)


def test_panel_training_records_a_run_and_repeats_exactly() -> None:
    actions = np.tile(np.linspace(0.0, 20.0, 40, dtype=np.float32)[:, None], (1, 6))
    for i in range(3):
        pose = {"x": 0.18 + 0.01 * i, "y": 0.0, "yaw_deg": 10.0 * i}
        dataset.add_episode(str(i), "synth", actions, actions, pose, True)

    first = policy.train()
    weights = policy.load_checkpoint()[1]["state_dict"]
    second = policy.train()
    again = policy.load_checkpoint()[1]["state_dict"]

    assert first["run"] != second["run"]
    assert all(torch.equal(weights[k], again[k]) for k in weights)
    one, two = (
        json.loads((paths.RUNS / m["run"] / "manifest.json").read_text()) for m in (first, second)
    )
    assert one["data"]["sha256"] == two["data"]["sha256"]
    assert (paths.RUNS / first["run"] / "policy.pt").is_file()


def test_checkpoint_from_the_old_network_is_refused() -> None:
    torch.save({"state_dict": {}}, paths.POLICY)
    with pytest.raises(RuntimeError, match="versión anterior"):
        policy.load_checkpoint()
