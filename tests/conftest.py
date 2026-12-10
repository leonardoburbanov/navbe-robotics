"""Golden tests must not depend on the local calibration files under data/."""

from pathlib import Path

import pytest

from navbe import motion, paths


@pytest.fixture(autouse=True)
def uncalibrated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("PROFILE", "GRASP_POSE", "CALIB", "TIPS", "SYNTH", "DEMOS", "TRIALS", "DATASET", "RUNS", "POLICY", "POLICY_META", "JOBS"):
        monkeypatch.setattr(paths, name, tmp_path / name.lower())
    monkeypatch.setattr(motion, "_PROFILE_CACHE", None)
