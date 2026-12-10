"""Gymnasium environment: the simulated robot plus one task, reproducible from a seed."""

from __future__ import annotations

from collections import deque

import gymnasium as gym
import mujoco
import numpy as np

from navbe import motion
from navbe.randomize import Randomizer
from navbe.robots import ACTIVE
from navbe.task import MarkerInPaper

EPISODE_STEPS = 393  # length of the scripted expert trajectory


class NavbeEnv(gym.Env):
    """30 Hz control of the arm in follower units (degrees, gripper 0..100).

    Observation: joint positions, then the marker pose as perceived at reset (x, y, sin yaw, cos yaw).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(self, randomization: str = "none", width: int = 320, height: int = 240,
                 max_steps: int = EPISODE_STEPS) -> None:
        self.model, self.data = motion.load()
        self.task = MarkerInPaper()
        self.randomizer = Randomizer(self.model, randomization)
        self.randomization = randomization
        self.render_mode = "rgb_array"
        self.max_steps = max_steps
        self._size = (width, height)
        self._renderer: mujoco.Renderer | None = None
        self._grip = self.model.joint("gripper").id
        self._grip_actuator = self.model.actuator("gripper").id
        self._grip_low = float(self.model.jnt_range[self._grip, 0])
        self._substeps = max(1, int(round(motion.DT / float(self.model.opt.timestep))))
        n = len(ACTIVE.joints)
        low = np.array([-180.0] * (n - 1) + [0.0], dtype=np.float32)
        high = np.array([180.0] * (n - 1) + [100.0], dtype=np.float32)
        self.action_space = gym.spaces.Box(low, high, dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n + 4,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._set_gripper_floor(self._grip_low)
        params = self.randomizer.apply(self.model, self.data, self.np_random)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.model.joint("gripper").qposadr.item()] = self.model.jnt_range[self._grip, 1]
        self.true_pose = self.task.sample(self.model, self.data, self.np_random)
        free = self.model.joint("marker_free").qposadr.item()
        self._start_qpos = self.data.qpos.copy()
        marker = self.data.qpos[free : free + 7].copy()

        xy_noise = self.np_random.normal(0.0, 1.0, 2) * params.get("pose_noise_m", 0.0)
        yaw_noise = self.np_random.normal() * params.get("yaw_noise_deg", 0.0)
        self.marker_pose = {
            "x": round(self.true_pose["x"] + float(xy_noise[0]), 4),
            "y": round(self.true_pose["y"] + float(xy_noise[1]), 4),
            "yaw_deg": round(self.true_pose["yaw_deg"] + float(yaw_noise), 1),
        }

        # Park the arm, keep the sampled marker.
        self._set_gripper_floor(motion.GRIP_SIM_LOW)
        motion.apply_action(self.model, self.data, {f"{name}.pos": ACTIVE.rest[name] for name in ACTIVE.joints})
        self.data.qpos[free : free + 7] = marker
        mujoco.mj_forward(self.model, self.data)

        rest = np.array([ACTIVE.rest[name] for name in ACTIVE.joints], dtype=np.float32)
        self._queue = deque([rest] * params.get("latency_steps", 0))
        self._backlash = params.get("backlash_deg", 0.0)
        self._target = rest.astype(np.float64)
        self._offsets = motion.arm_offsets()
        self.steps = 0
        self.params = params
        return self._observe(), {"marker_pose": self.marker_pose, "params": params}

    def step(self, action):
        self._queue.append(np.asarray(action, dtype=np.float32))
        command = self._queue.popleft().astype(np.float64)
        # Backlash: the joint only follows once the command leaves the dead band around it.
        half = self._backlash / 2.0
        arm = np.clip(self._target[:-1], command[:-1] - half, command[:-1] + half)
        self._target = np.append(arm, command[-1])
        motion.drive(self.model, self.data, dict(zip((f"{n}.pos" for n in ACTIVE.joints), self._target)),
                     self._offsets)
        for _ in range(self._substeps):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        success = self.task.success(self.model, self.data)
        truncated = self.steps >= self.max_steps
        reward = float(success and truncated)
        return self._observe(), reward, False, truncated, {"success": success}

    def expert_plan(self) -> list[dict[str, float]]:
        """Scripted IK trajectory for the current episode. Raises RuntimeError if unreachable."""
        saved = self.data.qpos.copy()
        # IK runs with the real gripper stop so the fixed pad clears the barrel on the way down.
        self._set_gripper_floor(self._grip_low)
        try:
            self.data.qpos[:] = self._start_qpos
            mujoco.mj_forward(self.model, self.data)
            frames, _ = motion.track(self.model, self.data, z_plane=self.task.grasp_plane)
        finally:
            self._set_gripper_floor(motion.GRIP_SIM_LOW)
            self.data.qpos[:] = saved
            self.data.qvel[:] = 0.0
            mujoco.mj_forward(self.model, self.data)
        return frames

    def render(self) -> np.ndarray:
        renderer = self.renderer
        renderer.update_scene(self.data, camera="overhead")
        return renderer.render()

    def jpeg(self) -> str:
        """Current frame as base64 JPEG for the live panel."""
        return motion.render_jpeg(self.renderer, self.data)

    @property
    def renderer(self) -> mujoco.Renderer:
        if self._renderer is None:
            self._renderer = motion.make_renderer(self.model, *self._size)
        return self._renderer

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def _observe(self) -> np.ndarray:
        joints = []
        for name in ACTIVE.joints[:-1]:
            angle = self.data.qpos[self.model.joint(name).qposadr.item()]
            joints.append(float(np.rad2deg(angle)) - self._offsets[name])
        low, high = self.model.jnt_range[self._grip]
        grip = float(self.data.qpos[self.model.joint("gripper").qposadr.item()])
        joints.append(float(np.clip((grip - low) / (high - low), 0.0, 1.0) * 100.0))
        yaw = np.deg2rad(self.marker_pose["yaw_deg"])
        cond = [self.marker_pose["x"], self.marker_pose["y"], np.sin(yaw), np.cos(yaw)]
        return np.array(joints + cond, dtype=np.float32)

    def _set_gripper_floor(self, low: float) -> None:
        self.model.jnt_range[self._grip, 0] = low
        self.model.actuator_ctrlrange[self._grip_actuator, 0] = low
