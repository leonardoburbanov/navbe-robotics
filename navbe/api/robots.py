"""Robot descriptions, pipeline progress and experiment results. All read-only."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException

from navbe import dataset, health, live, motion, paths, policy, robots, see

router = APIRouter()


def _spec(robot_id: str) -> robots.RobotSpec:
    if robot_id not in robot_ids():
        raise HTTPException(status_code=404, detail=f"robot desconocido: {robot_id}")
    return robots.load(robot_id)


def robot_ids() -> list[str]:
    return sorted(p.stem for p in robots.CONFIGS.glob("*.yaml"))


@router.get("/robots")
def list_robots() -> list[dict[str, str]]:
    return [{"id": i, "name": robots.load(i).name} for i in robot_ids()]


@router.get("/robots/{robot_id}/spec")
def robot_spec(robot_id: str) -> dict[str, Any]:
    return _spec(robot_id).model_dump()


@router.get("/robots/{robot_id}/pipeline")
def pipeline(robot_id: str) -> dict[str, Any]:
    """The one definition of progress. Every screen reads it from here."""
    _spec(robot_id)
    # ponytail: data/ holds one robot's files; key them by robot id when a second one records data.
    if robot_id != robots.ACTIVE.id:
        raise HTTPException(status_code=404, detail=f"{robot_id} aún no tiene datos")
    see.load_env()
    setup = {
        "openrouter": health.CHECKS["openrouter"]()[0],
        "profile": paths.PROFILE.is_file(),
        "calib": paths.CALIB.is_file(),
        "tips": paths.TIPS.is_file(),
        "grasp": paths.GRASP_POSE.is_file(),
    }
    episodes = [e for e in dataset.labels().values() if dataset.usable(e)]
    real = sum(e["source"] in policy.SOURCES["real"] for e in episodes)
    has_policy = health.CHECKS["policy"]()[0]
    trials = [e for e in dataset.labels().values() if e["source"] == "arena" and e.get("mode") == "policy"]
    meta = json.loads(paths.POLICY_META.read_text(encoding="utf-8")) if paths.POLICY_META.is_file() else {}
    evaluated = live.snapshot().get("policy_eval", {}).get("status") == "ok"

    steps = [
        ("align", "Alinear", "zero-pose, hover y touch-z en Taller", motion.sim_alignment()["ok"], "calibrate"),
        ("data", "Datos", f"al menos {policy.MIN_EPISODES} episodios (sim o demo con líder)",
         len(episodes) >= policy.MIN_EPISODES, "sim"),
        ("train", "Entrenar", "elige la fuente y entrena la política", has_policy, "train"),
        ("evaluate", "Validar en sim", "la política debe pasar la prueba en MuJoCo", evaluated, "eval"),
        ("arena", "Arena real", "corre la Arena en modo Política", bool(trials), "monitor"),
        ("retrain", "Reentrenar", "aprueba ensayos reales y entrena con fuente Híbrido",
         has_policy and meta.get("real_episodes", 0) > 0, "train"),
    ]
    return {
        "setup": setup,
        "episodes": {"usable": len(episodes), "real": real},
        "steps": [dict(zip(("id", "label", "hint", "done", "view"), s)) for s in steps],
    }


@router.get("/experiments")
def experiments() -> list[dict[str, Any]]:
    """Runs that measured a success rate, newest first."""
    found = []
    for manifest in sorted(paths.RUNS.glob("*/manifest.json"), reverse=True):
        run = json.loads(manifest.read_text(encoding="utf-8"))
        if "evaluation" in run:
            found.append(run)
    return found
