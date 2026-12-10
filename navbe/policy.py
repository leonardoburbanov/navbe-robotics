"""Behavior Cloning MLP policy trained on synthetic and/or real episodes and evaluated in MuJoCo."""

from __future__ import annotations

import json
import math
import shutil
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from navbe import dataset, live, motion, paths, runs
from navbe.env import NavbeEnv

DataSource = Literal["synth", "real", "hybrid"]

MIN_EPISODES = 3
EPOCHS = 200
BATCH_SIZE = 1024
# What the network sees. Saved in the checkpoint so an old one is refused instead of misread.
INPUTS = "marker+time"
LR = 2e-3
EVAL_PUBLISH_DT = 1.0 / 10.0


def _build_mlp() -> nn.Sequential:
    """MLP mapping [marker x, y, sin(yaw), cos(yaw), t_norm] -> 6 joint targets."""
    # ponytail: joint positions are deliberately not an input. With them the network learns to
    # repeat where the arm already is and never moves (0/40 against 31/40 without). The price is
    # that it cannot react to a disturbance; action chunking is the next step if that matters.
    return nn.Sequential(
        nn.Linear(5, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 6),
    )


SOURCES: dict[str, tuple[str, ...]] = {
    "synth": ("synth",),
    "real": ("demo", "arena"),
    "hybrid": ("synth", "demo", "arena"),
}


def pack_episode(episode: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, Y): X is marker pose and normalized time; Y is the joint targets."""
    t_norm = np.linspace(0.0, 1.0, len(episode["actions"]), dtype=np.float32).reshape(-1, 1)
    return np.hstack([episode["cond"], t_norm]), episode["actions"]


def list_real_episodes() -> tuple[int, int]:
    """Return (episode_count, frame_count) of usable real episodes."""
    real = [e for e in dataset.labels().values() if e["source"] in SOURCES["real"] and dataset.usable(e)]
    return len(real), sum(e["n_frames"] for e in real)


def _load_episodes(source: DataSource) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, int]:
    """Load episodes according to source ('synth', 'real', or 'hybrid')."""
    loaded = dataset.load(SOURCES[source])
    if len(loaded) < MIN_EPISODES:
        raise RuntimeError(
            f"Se necesitan al menos {MIN_EPISODES} episodios para '{source}' (hay {len(loaded)})."
        )
    synth_count = sum(e["source"] == "synth" for e in loaded)
    return [pack_episode(e) for e in loaded], synth_count, len(loaded) - synth_count


def load_checkpoint(path: Path | None = None) -> tuple[nn.Sequential, dict[str, Any]]:
    """Load a checkpoint (by default the active one) for inference in MuJoCo or Arena."""
    path = path or paths.POLICY
    if not path.is_file():
        raise RuntimeError("Aún no hay política entrenada. Pulsa 'Entrenar política' primero.")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("inputs") != INPUTS:
        raise RuntimeError("La política guardada es de una versión anterior. Vuelve a entrenarla.")
    model = _build_mlp()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def condition(marker_xy: list[float], yaw_deg: float) -> np.ndarray:
    """The marker pose as the policy expects it: x, y, sin(yaw), cos(yaw)."""
    # The marker looks the same turned 180 degrees; training only saw -90..90.
    yaw = np.deg2rad((yaw_deg + 90.0) % 180.0 - 90.0)
    return np.array([marker_xy[0], marker_xy[1], np.sin(yaw), np.cos(yaw)], dtype=np.float32)


def predict_step(
    model: nn.Sequential,
    ckpt: dict[str, Any],
    cond: np.ndarray,
    step: int,
    n_steps: int,
) -> np.ndarray:
    """Run one normalized forward pass and return 6 joint targets in follower units."""
    x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32)
    x_std = np.asarray(ckpt["x_std"], dtype=np.float32)
    y_mean = np.asarray(ckpt["y_mean"], dtype=np.float32)
    y_std = np.asarray(ckpt["y_std"], dtype=np.float32)
    t_norm = np.array([min(1.0, step / max(1, n_steps - 1))], dtype=np.float32)
    feat = (np.concatenate([cond.astype(np.float32), t_norm]) - x_mean) / x_std
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(feat).unsqueeze(0)).squeeze(0).numpy()
    return (pred_norm * y_std + y_mean).astype(np.float32)


def fit(
    episodes: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
    epochs: int = EPOCHS,
    stop: threading.Event | None = None,
    on_epoch: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train on an 80/20 split by episode. Returns (checkpoint, training metrics)."""
    if len(episodes) < MIN_EPISODES:
        raise RuntimeError(f"Se necesitan al menos {MIN_EPISODES} episodios (hay {len(episodes)}).")
    stop = stop or threading.Event()
    torch.manual_seed(seed)
    order = np.random.default_rng(seed).permutation(len(episodes))
    n_val = max(1, int(round(len(episodes) * 0.2)))

    X_train = np.vstack([episodes[i][0] for i in order[n_val:]]).astype(np.float32)
    Y_train = np.vstack([episodes[i][1] for i in order[n_val:]]).astype(np.float32)
    X_val = np.vstack([episodes[i][0] for i in order[:n_val]]).astype(np.float32)
    Y_val = np.vstack([episodes[i][1] for i in order[:n_val]]).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_mean = X_train.mean(axis=0)
    x_std = np.maximum(X_train.std(axis=0), 1e-5)
    y_mean = Y_train.mean(axis=0)
    y_std = np.maximum(Y_train.std(axis=0), 1e-5)
    x_t = torch.from_numpy((X_train - x_mean) / x_std).to(device)
    y_t = torch.from_numpy((Y_train - y_mean) / y_std).to(device)
    xv_t = torch.from_numpy((X_val - x_mean) / x_std).to(device)
    yv_t = torch.from_numpy((Y_val - y_mean) / y_std).to(device)

    model = _build_mlp().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    steps = math.ceil(len(x_t) / BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    loss_fn = nn.MSELoss()
    metrics: dict[str, Any] = {
        "epochs": 0,
        "final_loss": None,
        "final_val_loss": None,
        "loss_history": [],
        "val_loss_history": [],
        "device": "CUDA" if device.type == "cuda" else "CPU",
        "frames_used": len(x_t) + len(xv_t),
    }

    for epoch in range(1, epochs + 1):
        if stop.is_set():
            break
        model.train()
        perm = torch.randperm(len(x_t), device=device)
        total = 0.0
        for start in range(0, len(x_t), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(x_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
            schedule.step()
            total += float(loss.item()) * len(idx)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(xv_t), yv_t).item())
        metrics["epochs"] = epoch
        metrics["final_loss"] = round(total / len(x_t), 5)
        metrics["final_val_loss"] = round(val_loss, 5)
        metrics["loss_history"].append(metrics["final_loss"])
        metrics["val_loss_history"].append(metrics["final_val_loss"])
        if on_epoch and (epoch == 1 or epoch % 4 == 0 or epoch == epochs):
            on_epoch(metrics)

    checkpoint = {
        "inputs": INPUTS,
        "state_dict": model.cpu().state_dict(),
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "avg_steps": int(round(float(np.mean([len(ep[1]) for ep in episodes])))),
    }
    return checkpoint, metrics


def train(stop: threading.Event | None = None, source: DataSource = "synth") -> dict[str, Any]:
    """Train from the panel: record the run and make its checkpoint the active one."""
    episodes, synth_count, real_count = _load_episodes(source)
    counts = {
        "source": source,
        "episodes_used": len(episodes),
        "synth_episodes": synth_count,
        "real_episodes": real_count,
    }

    def publish(status: str, m: dict[str, Any]) -> None:
        live.publish({"policy_train": {
            "status": status, "epoch": m["epochs"], "epochs": EPOCHS, "loss": m["final_loss"],
            "val_loss": m["final_val_loss"], "loss_history": m["loss_history"],
            "val_loss_history": m["val_loss_history"], "device": m["device"],
            "frames_used": m["frames_used"], **counts,
        }})

    checkpoint, metrics = fit(episodes, stop=stop, on_epoch=lambda m: publish("running", m))
    folder = runs.new_run(f"panel_{source}")
    torch.save(checkpoint, folder / "policy.pt")
    paths.POLICY.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / "policy.pt", paths.POLICY)
    meta = {**counts, **metrics, "run": folder.name, "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    paths.POLICY_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    runs.write_manifest(
        folder,
        config={"source": source, "seed": 42, "epochs": EPOCHS},
        data={**counts, "sha256": runs.data_hash(episodes)},
        training={k: metrics[k] for k in ("final_loss", "final_val_loss", "epochs", "device")},
        checkpoint="policy.pt",
    )
    publish("done", metrics)
    return meta


def evaluate(
    stop: threading.Event | None = None,
    seed: int | None = None,
    randomization: str = "visual",
) -> dict[str, Any]:
    """Run the trained neural policy in MuJoCo (no IK planner) and stream frames."""
    stop = stop or threading.Event()
    model, ckpt = load_checkpoint()
    n_steps = int(ckpt.get("avg_steps", 393))
    seed = seed if seed is not None else int(time.time())

    env = NavbeEnv(randomization, max_steps=n_steps)
    try:
        obs, info = env.reset(seed=seed)
        pose = info["marker_pose"]
        n_joints = len(motion.JOINTS)
        start_z = float(env.data.geom("marker").xpos[2])
        max_z = start_z
        last_pub = 0.0

        for step in range(n_steps):
            if stop.is_set():
                break
            pred = predict_step(model, ckpt, obs[n_joints:], step, n_steps)
            obs, _reward, _terminated, _truncated, _info = env.step(pred)
            max_z = max(max_z, float(env.data.geom("marker").xpos[2]))

            now = time.perf_counter()
            if (now - last_pub) >= EVAL_PUBLISH_DT:
                live.publish(
                    {
                        "policy_eval": {
                            "status": "running",
                            "step": step + 1,
                            "n_steps": n_steps,
                            "jpeg": env.jpeg(),
                            "covered": False,
                            "lift_cm": round((max_z - start_z) * 100.0, 1),
                            "marker_pose": pose,
                        }
                    }
                )
                last_pub = now

        covered = env.task.success(env.model, env.data)
        out = {
            "status": "ok" if covered else "fallo",
            "step": n_steps,
            "n_steps": n_steps,
            "jpeg": env.jpeg(),
            "covered": covered,
            "lift_cm": round((max_z - start_z) * 100.0, 1),
            "marker_pose": pose,
            "seed": seed,
            "randomization": randomization,
        }
        live.publish({"policy_eval": out})
        return out
    finally:
        env.close()
