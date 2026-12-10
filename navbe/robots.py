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

    @model_validator(mode="after")
    def _joint_names_agree(self) -> RobotSpec:
        if set(self.rest) != set(self.joints):
            raise ValueError("rest must give one value per joint")
        if not set(self.ik_joints) <= set(self.joints):
            raise ValueError("ik_joints must be a subset of joints")
        return self


def load(robot_id: str) -> RobotSpec:
    """Read and validate one robot config."""
    path = CONFIGS / f"{robot_id}.yaml"
    return RobotSpec.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# ponytail: one active robot, picked at import. Phase 6 adds the selector.
ACTIVE = load("so101")
