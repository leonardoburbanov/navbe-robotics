"""Leader teleop: copy joints to the follower and save a grasp pose on Enter."""

import json
import time

try:
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

from so101 import park
from so101 import paths

LEADER_PORT = "COM3"
LEADER_ID = "my_awesome_leader_arm"
FOLLOWER_PORT = "COM4"
FOLLOWER_ID = "follower"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DT = 1.0 / 30.0


def main() -> None:
    """Mirror the leader onto the follower. Enter stores the current grasp joints."""
    print("Mueve el leader hasta el agarre vertical que quieras.")
    print("Enter en esta consola guarda la pose y cierra.")
    park.require_serial(LEADER_PORT, FOLLOWER_PORT)
    input("Enter para conectar leader+follower... ")

    leader = SO101Leader(SO101LeaderConfig(port=LEADER_PORT, id=LEADER_ID))
    follower = SO101Follower(
        SO101FollowerConfig(
            port=FOLLOWER_PORT, id=FOLLOWER_ID, disable_torque_on_disconnect=False
        )
    )
    leader.connect()
    follower.connect()
    try:
        while True:
            action = leader.get_action()
            follower.send_action(action)
            if _enter_pressed():
                pose = {name: float(action[f"{name}.pos"]) for name in JOINTS}
                paths.GRASP_POSE.parent.mkdir(parents=True, exist_ok=True)
                paths.GRASP_POSE.write_text(json.dumps(pose, indent=2), encoding="utf-8")
                profile = (
                    json.loads(paths.PROFILE.read_text(encoding="utf-8"))
                    if paths.PROFILE.is_file()
                    else {}
                )
                profile["gripper_hold"] = round(max(4.0, float(pose["gripper"])), 2)
                profile.setdefault("gripper_open", 65.0)
                paths.PROFILE.write_text(json.dumps(profile, indent=2), encoding="utf-8")
                print(json.dumps(pose, indent=2))
                print(f"Guardado en {paths.GRASP_POSE} y {paths.PROFILE}")
                return
            time.sleep(DT)
    finally:
        if follower.is_connected:
            follower.disconnect()
        if leader.is_connected:
            leader.disconnect()


def _enter_pressed() -> bool:
    """True when Enter was hit in this console (Windows)."""
    try:
        import msvcrt
    except ImportError:
        return False
    while msvcrt.kbhit():
        if msvcrt.getwch() in ("\r", "\n"):
            return True
    return False


if __name__ == "__main__":
    main()
