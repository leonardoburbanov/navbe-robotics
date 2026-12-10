"""The only place that builds LeRobot arm objects."""

from __future__ import annotations

from typing import Any

from navbe.robots import ACTIVE


def make_follower(**config: Any):
    """Follower arm that keeps torque on disconnect. Extra kwargs go to the LeRobot config."""
    try:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    return SO101Follower(
        SO101FollowerConfig(
            port=ACTIVE.follower.port,
            id=ACTIVE.follower.id,
            disable_torque_on_disconnect=False,
            **config,
        )
    )


def make_leader():
    """Leader arm used for teleoperation."""
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    return SO101Leader(SO101LeaderConfig(port=ACTIVE.leader.port, id=ACTIVE.leader.id))
