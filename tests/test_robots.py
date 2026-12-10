"""The robot config matches the simulation model and reaches the hardware layer."""

import mujoco
import pytest
from pydantic import ValidationError

from navbe import hw, paths, robots


def test_so101_matches_mjcf() -> None:
    spec = robots.load("so101")
    model = mujoco.MjModel.from_xml_path(str(paths.ROOT / spec.mjcf))
    for name in spec.joints:
        assert model.joint(name).id >= 0
        assert model.actuator(name).id >= 0
    assert (paths.ROOT / spec.urdf).is_file()


def test_arms_are_built_from_the_config() -> None:
    follower = hw.make_follower(position_p_coefficient=24)
    assert follower.config.port == "COM4"
    assert follower.config.disable_torque_on_disconnect is False
    assert follower.config.position_p_coefficient == 24
    assert hw.make_leader().config.port == "COM3"


def test_incomplete_rest_pose_is_rejected() -> None:
    data = robots.load("so101").model_dump()
    del data["rest"]["gripper"]
    with pytest.raises(ValidationError):
        robots.RobotSpec.model_validate(data)
