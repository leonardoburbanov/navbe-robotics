"""Domain randomization: sample one episode's physics and looks from configs/randomization.yaml."""

from __future__ import annotations

import mujoco
import numpy as np
import yaml

from navbe import paths

CONFIG = paths.ROOT / "configs" / "randomization.yaml"
_FIELDS = ("geom_friction", "body_mass", "body_inertia", "dof_damping",
           "actuator_gainprm", "actuator_biasprm", "light_pos", "mat_rgba")


def levels() -> dict[str, dict[str, list[float]]]:
    """All randomization levels by name."""
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


class Randomizer:
    """Applies a level to a model, always starting again from the nominal values."""

    def __init__(self, model: mujoco.MjModel, level: str) -> None:
        available = levels()
        if level not in available:
            raise ValueError(f"nivel de randomización '{level}' no existe: {sorted(available)}")
        self.ranges = available[level]
        self._nominal = {name: getattr(model, name).copy() for name in _FIELDS}
        self._ambient = model.vis.headlight.ambient.copy()
        self._diffuse = model.vis.headlight.diffuse.copy()

    def apply(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> dict[str, float]:
        """Sample every parameter of the level, write it into the model and return the values."""
        for name, value in self._nominal.items():
            getattr(model, name)[:] = value
        model.vis.headlight.ambient[:] = self._ambient
        model.vis.headlight.diffuse[:] = self._diffuse

        p = {key: float(rng.uniform(*bounds)) for key, bounds in self.ranges.items()}
        if "latency_steps" in p:
            low, high = self.ranges["latency_steps"]
            p["latency_steps"] = int(rng.integers(low, high + 1))

        for axis, key in enumerate(("light_x_m", "light_y_m", "light_z_m")):
            if key in p:
                model.light_pos[0, axis] = p[key]
        if "ambient" in p:
            model.vis.headlight.ambient[:] = p["ambient"]
        if "diffuse" in p:
            model.vis.headlight.diffuse[:] = p["diffuse"]
        if "marker_tint" in p:
            mat = model.material("marker").id
            tint = rng.uniform(*self.ranges["marker_tint"], size=3)
            model.mat_rgba[mat, :3] = np.clip(model.mat_rgba[mat, :3] + tint, 0.0, 1.0)

        model.geom_friction[:] *= p.get("friction_scale", 1.0)
        marker = model.body("marker").id
        model.body_mass[marker] *= p.get("marker_mass_scale", 1.0)
        model.body_inertia[marker] *= p.get("marker_mass_scale", 1.0)
        model.dof_damping[:] *= p.get("joint_damping_scale", 1.0)
        kp = p.get("actuator_kp_scale", 1.0)
        model.actuator_gainprm[:, 0] *= kp
        model.actuator_biasprm[:, 1] *= kp
        mujoco.mj_setConst(model, data)
        return p
