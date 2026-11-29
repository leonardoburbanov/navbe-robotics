"""Parked follower pose and the tool that moves there, then releases torque."""

import time

try:
    from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
except ImportError:
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

PORT = "COM4"
ROBOT_ID = "follower"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
REST = {
    "shoulder_pan": 1.5,
    "shoulder_lift": -104.0,
    "elbow_flex": 96.8,
    "wrist_flex": 73.1,
    "wrist_roll": 0.4,
    "gripper": 42.8,
}
DT = 1.0 / 30.0
MAX_STEP = 1.0


def require_serial(*ports: str) -> None:
    """Exit if a USB serial port is not plugged in right now.

    Windows keeps ghost COM names after unplug. Only ports returned by
    list_ports are actually openable.
    """
    from serial.tools import list_ports

    found = [item.device for item in list_ports.comports()]
    missing = [port for port in ports if port not in found]
    if not missing:
        return
    seen = ", ".join(found) or "ninguno"
    names = ", ".join(missing)
    raise SystemExit(
        f"No está el puerto {names}. Puertos serie conectados: {seen}. "
        "Enchufa el USB del CH343 (follower COM4, leader COM3) y vuelve a correr."
    )


def _step(pose: dict[str, float]) -> bool:
    """Move each joint one step toward rest. Return True when every joint is there."""
    arrived = True
    for name in JOINTS:
        delta = REST[name] - pose[name]
        if abs(delta) <= MAX_STEP:
            pose[name] = REST[name]
            continue
        pose[name] += MAX_STEP if delta > 0 else -MAX_STEP
        arrived = False
    return arrived


def main() -> None:
    """Go to rest, wait until the arm is held, then turn the servos off."""
    require_serial(PORT)
    robot = SO101Follower(
        SO101FollowerConfig(port=PORT, id=ROBOT_ID, disable_torque_on_disconnect=False)
    )
    robot.bus.connect()
    released = False
    try:
        present = robot.bus.sync_read("Present_Position")
        pose = {name: float(present[name]) for name in JOINTS}
        robot.bus.sync_write("Goal_Position", pose)
        robot.bus.enable_torque()
        while True:
            arrived = _step(pose)
            robot.send_action({f"{name}.pos": pose[name] for name in JOINTS})
            if arrived:
                break
            time.sleep(DT)
        print("En reposo. Sujeta el brazo.")
        input("Enter suelta los servos. ")
        robot.bus.disable_torque(num_retry=5)
        released = True
    finally:
        if robot.is_connected:
            robot.bus.disconnect(disable_torque=released)


if __name__ == "__main__":
    main()
