"""The task: where each episode starts and what counts as success."""

from __future__ import annotations

import mujoco
import numpy as np
import yaml

from navbe import paths, table

CONFIGS = paths.ROOT / "configs" / "tasks"


class MarkerInPaper:
    """Bring the highlighter from outside the sheet to fully inside it."""

    def __init__(self) -> None:
        cfg = yaml.safe_load((CONFIGS / "marker_in_paper.yaml").read_text(encoding="utf-8"))
        self.spawn = cfg["spawn"]
        self.grasp_plane: list[float] = cfg["grasp_plane"]

    def sample(self, model: mujoco.MjModel, data: mujoco.MjData, rng: np.random.Generator) -> dict[str, float]:
        """Place the marker at a reachable pose outside the sheet and return that pose."""
        free = model.joint("marker_free").qposadr.item()
        dof = model.joint("marker_free").dofadr.item()
        z = float(model.body("paper").pos[2] + model.geom("marker").size[2])
        for _ in range(200):
            rad = float(rng.uniform(*self.spawn["radius_m"]))
            ang = float(rng.uniform(*self.spawn["angle_rad"]))
            yaw = float(np.deg2rad(rng.uniform(*self.spawn["yaw_deg"])))
            x, y = rad * float(np.cos(ang)), rad * float(np.sin(ang))
            data.qpos[free : free + 7] = [x, y, z, np.cos(yaw / 2.0), 0.0, 0.0, np.sin(yaw / 2.0)]
            data.qvel[dof : dof + 6] = 0.0
            mujoco.mj_forward(model, data)
            if not self.success(model, data):
                return {"x": round(x, 4), "y": round(y, 4), "yaw_deg": round(float(np.degrees(yaw)), 1)}
        raise RuntimeError("no se encontró pose válida fuera de la hoja")

    def success(self, model: mujoco.MjModel, data: mujoco.MjData) -> bool:
        """True when the whole marker lies inside the sheet."""
        return bool(table.covered(model, data))
