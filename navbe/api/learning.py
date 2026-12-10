"""Synthetic data, training and evaluation. None of it needs the arm."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from navbe import policy, synth
from navbe.api.common import finish_job, start_job

router = APIRouter()


class PolicyTrainBody(BaseModel):
    """Dataset source for BC policy training."""

    source: str = "synth"


@router.post("/jobs/train")
def train_start() -> dict[str, Any]:
    return start_job("train", synth.run)


@router.post("/jobs/train/stop")
def train_stop() -> dict[str, bool]:
    return finish_job("train")


@router.get("/synth/summary")
def synth_summary() -> dict[str, Any]:
    return synth.dataset_summary()


@router.post("/jobs/policy/train")
def policy_train_start(body: PolicyTrainBody | None = None) -> dict[str, Any]:
    source = (body.source if body else "synth").strip()
    if source not in ("synth", "real", "hybrid"):
        raise HTTPException(status_code=400, detail=f"fuente desconocida: {source}")
    return start_job("policy-train", lambda stop: policy.train(stop, source=source))


@router.post("/jobs/policy/train/stop")
def policy_train_stop() -> dict[str, bool]:
    return finish_job("policy-train")


@router.post("/jobs/policy/eval")
def policy_eval_start() -> dict[str, Any]:
    return start_job("policy-eval", policy.evaluate)


@router.post("/jobs/policy/eval/stop")
def policy_eval_stop() -> dict[str, bool]:
    return finish_job("policy-eval")
