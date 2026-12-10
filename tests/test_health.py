"""Failures stop the arm: preflight before a job, monitors during the motion."""

import numpy as np
import pytest

from navbe import health, motion, policy, watch

NAMES = [f"{name}.pos" for name in motion.JOINTS]
HOME = dict.fromkeys(NAMES, 0.0)


class FakeArm:
    """Follows commands, except that it can jam, go silent, or overheat."""

    def __init__(self, jam_after: int | None = None, mute: bool = False, temp: int = 30) -> None:
        self.pose, self.jam_after, self.mute, self.temp = dict(HOME), jam_after, mute, temp
        self.sent: list[dict] = []
        self.bus = self

    def send_action(self, action: dict) -> None:
        self.sent.append(dict(action))
        if self.jam_after is None or len(self.sent) <= self.jam_after:
            self.pose.update(action)

    def get_observation(self) -> dict:
        if self.mute:
            raise ConnectionError("no response")
        return dict(self.pose)

    def sync_read(self, register: str, normalize: bool = True) -> dict:
        return dict.fromkeys(motion.JOINTS, self.temp)


def _sweep(n: int = 90) -> list[dict[str, float]]:
    return [{**HOME, "shoulder_lift.pos": float(i)} for i in range(n)]


def _play(arm: FakeArm, **kwargs) -> dict:
    model, data = motion.load()
    return watch._play(arm, _sweep(), model, data, None, {}, **kwargs)


@pytest.fixture(autouse=True)
def no_rendering_or_waiting(monkeypatch) -> None:
    monkeypatch.setattr(motion, "render_jpeg", lambda *_: "")
    monkeypatch.setattr(motion, "DT", 0.0)


def test_healthy_arm_finishes_the_motion() -> None:
    arm = FakeArm()
    _play(arm)
    assert len(arm.sent) == 90


@pytest.mark.parametrize(
    ("arm", "reason", "latest"),
    [
        (FakeArm(jam_after=10), "no sigue la orden: shoulder_lift", 50),
        (FakeArm(mute=True), "lectura de los servos", health.READ_FAILS),
        (FakeArm(temp=80), "80 °C", 1),
    ],
)
def test_motion_stops_early(arm: FakeArm, reason: str, latest: int) -> None:
    with pytest.raises(health.Fault, match=reason):
        _play(arm)
    assert len(arm.sent) <= latest


def test_unplugged_camera_stops_the_motion() -> None:
    class DeadCamera:
        def read(self):
            raise RuntimeError("unplugged")

    arm = FakeArm()
    with pytest.raises(health.Fault, match="cámara"):
        _play(arm, cam=DeadCamera())
    assert len(arm.sent) < 20


def test_after_a_fault_the_arm_stops_pushing_and_goes_to_rest(monkeypatch) -> None:
    monkeypatch.setattr(watch.time, "sleep", lambda _s: None)
    monkeypatch.setattr(motion, "DT", 1 / 30)  # the rest move is timed from it
    arm = FakeArm()
    arm.pose["shoulder_lift.pos"] = 40.0
    model, data = motion.load()
    watch._stop_and_park(arm, model, data, None, health.Fault("x"))
    assert arm.sent[0]["shoulder_lift.pos"] == 40.0
    assert arm.sent[-1] == pytest.approx({f"{k}.pos": v for k, v in watch.park.REST.items()})


def test_sustained_clamping_is_a_fault() -> None:
    monitor = health.Monitor()
    with pytest.raises(health.Fault, match="bruscos"):
        for _ in range(health.SATURATED_TICKS):
            monitor.saturation(True)


def test_policy_refuses_a_marker_far_from_its_training_data() -> None:
    ckpt = {"x_mean": [0.18, 0.0, 0, 0, 0], "x_std": [0.02, 0.08, 1, 1, 1]}
    assert health.out_of_distribution(policy.condition([0.20, 0.05], 30), ckpt) is None
    assert "lejos" in health.out_of_distribution(policy.condition([0.35, 0.0], 0), ckpt)


def test_policy_treats_a_flipped_marker_as_the_same() -> None:
    np.testing.assert_allclose(policy.condition([0, 0], 150), policy.condition([0, 0], -30), atol=1e-6)


def test_preflight_blocks_on_failures_and_only_warns_about_age(monkeypatch) -> None:
    monkeypatch.setitem(health.CHECKS, "follower", lambda: (True, "ok"))
    monkeypatch.setitem(health.CHECKS, "camera", lambda: (False, "la cámara no responde"))
    monkeypatch.setitem(health.CHECKS, "openrouter", lambda: (True, "ok"))
    results = health.preflight("monitor", mode="policy")  # no calibration or policy in tmp
    failed = {r["name"] for r in results if not r["ok"]}
    assert failed == {"camera", "calib", "policy"}
    assert "cámara" in health.blockers(results)
    warning = {"name": "calib_age", "ok": False, "blocking": False, "detail": "vieja"}
    assert health.blockers([warning]) == ""
