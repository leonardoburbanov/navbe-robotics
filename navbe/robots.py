"""Robot description loaded from configs/robots/<id>.yaml."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

CONFIGS = Path(__file__).resolve().parent.parent / "configs" / "robots"


class Arm(BaseModel):
    """One serial arm: USB port and the id LeRobot stores its calibration under."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    port: str
    id: str


class JointHelp(BaseModel):
    """How the panel names and explains one joint."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    what: str


class RobotSpec(BaseModel):
    """What the rest of the code needs to know about a robot model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    mjcf: str
    urdf: str
    joints: list[str]
    ik_joints: list[str]
    rest: dict[str, float]
    follower: Arm
    leader: Arm
    joint_help: dict[str, JointHelp]
    gripper_urdf_rad: tuple[float, float]  # URDF gripper angle at 0 (closed) and 100 (open)

    @model_validator(mode="after")
    def _joint_names_agree(self) -> RobotSpec:
        if set(self.rest) != set(self.joints):
            raise ValueError("rest must give one value per joint")
        if set(self.joint_help) != set(self.joints):
            raise ValueError("joint_help must describe every joint")
        if not set(self.ik_joints) <= set(self.joints):
            raise ValueError("ik_joints must be a subset of joints")
        return self


def load(robot_id: str) -> RobotSpec:
    """Read and validate one robot config."""
    path = CONFIGS / f"{robot_id}.yaml"
    return RobotSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# ponytail: the backend drives one robot, picked at import. Make it a setting with the second robot.
ACTIVE = load("so101")
