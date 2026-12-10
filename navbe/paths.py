"""Repo paths used by the watch cycle and setup tools."""

from pathlib import Path

from navbe.robots import ACTIVE

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / ACTIVE.mjcf
DATA = ROOT / "data"
CALIB = DATA / "table_calib.npz"
TIPS = DATA / "table_tips.npz"
GRASP_POSE = DATA / "grasp_pose.json"
PROFILE = DATA / "robot_profile.json"
TRIALS = DATA / "trials"
SYNTH = DATA / "synth"
DEMOS = DATA / "demos"
DATASET = DATA / "dataset"
RUNS = ROOT / "runs"
JOBS = DATA / "jobs.jsonl"
POLICY = DATA / "synth_policy.pt"
POLICY_META = DATA / "synth_policy.json"
ENV = ROOT / ".env"
CALIB_SHOT = ROOT / "p23_calib.jpg"
