"""The environment is reproducible from its seed and randomizes what the config says."""

import json

import mujoco
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from navbe import motion, paths, randomize
from navbe.env import NavbeEnv
from navbe.robots import ACTIVE


def _rollout(env: NavbeEnv, seed: int, steps: int) -> np.ndarray:
    obs, _ = env.reset(seed=seed)
    frames = env.expert_plan()
    trace = [obs]
    for frame in frames[:steps]:
        obs, *_ = env.step(np.array([frame[f"{n}.pos"] for n in motion.JOINTS], dtype=np.float32))
        trace.append(obs)
    return np.array(trace)


def test_follows_the_gymnasium_api() -> None:
    check_env(NavbeEnv("full"), skip_render_check=True)


@pytest.mark.parametrize("level", ["none", "full"])
def test_same_seed_same_trajectory(level: str) -> None:
    env = NavbeEnv(level)
    first = _rollout(env, 7, 120)
    _rollout(env, 8, 30)  # a different episode in between must not leak into the next one
    np.testing.assert_array_equal(_rollout(env, 7, 120), first)
    np.testing.assert_array_equal(_rollout(NavbeEnv(level), 7, 120), first)


def test_randomization_changes_physics_and_resets_to_nominal() -> None:
    env = NavbeEnv("dynamics")
    nominal = env.model.geom_friction.copy()
    env.reset(seed=1)
    scale = env.params["friction_scale"]
    np.testing.assert_allclose(env.model.geom_friction, nominal * scale)
    env.reset(seed=2)
    np.testing.assert_allclose(env.model.geom_friction, nominal * env.params["friction_scale"])  # no compounding
    assert env.params["friction_scale"] != scale


def test_full_level_is_visual_plus_dynamics() -> None:
    levels = randomize.levels()
    assert levels["none"] == {}
    assert set(levels["full"]) == set(levels["visual"]) | set(levels["dynamics"])


def test_unknown_level_is_rejected() -> None:
    with pytest.raises(ValueError):
        NavbeEnv("extreme")


@pytest.mark.parametrize("hold", [10.0, 30.9])
def test_taught_grip_hold_closes_the_sim_jaw(hold: float) -> None:
    paths.PROFILE.write_text(json.dumps({"gripper_hold": hold}), encoding="utf-8")
    env = NavbeEnv("none")
    env.reset(seed=0)
    action = {f"{n}.pos": ACTIVE.rest[n] for n in ACTIVE.joints} | {"gripper.pos": hold}
    motion.drive(env.model, env.data, action, motion.arm_offsets())
    closed = env.model.jnt_range[env.model.joint("gripper").id][0]
    assert env.data.ctrl[env.model.actuator("gripper").id] == closed


def test_success_means_marker_inside_the_sheet() -> None:
    env = NavbeEnv("none")
    env.reset(seed=0)
    assert not env.task.success(env.model, env.data)  # every episode starts outside
    adr = env.model.joint("marker_free").qposadr.item()
    env.data.qpos[adr : adr + 3] = env.data.geom("paper").xpos + [0.0, 0.0, 0.01]
    env.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(env.model, env.data)
    assert env.task.success(env.model, env.data)


def test_expert_solves_the_nominal_task() -> None:
    env = NavbeEnv("none")
    wins = 0
    for seed in range(10):
        env.reset(seed=seed)
        frames = env.expert_plan()
        env.max_steps = len(frames)
        for frame in frames:
            *_, info = env.step(np.array([frame[f"{n}.pos"] for n in motion.JOINTS], dtype=np.float32))
        wins += info["success"]
    assert wins >= 7  # about 83 % over 60 seeds when written; near zero means the grasp broke
