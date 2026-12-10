"""Behavior Cloning MLP policy trained on synthetic and/or real episodes and evaluated closed-loop."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Literal

import numpy as np
import torch
from torch import nn

from navbe import dataset, live, motion, paths
from navbe.env import NavbeEnv

DataSource = Literal["synth", "real", "hybrid"]

MIN_EPISODES = 3
EPOCHS = 120
BATCH_SIZE = 256
LR = 2e-3
EVAL_PUBLISH_DT = 1.0 / 10.0


def _build_mlp() -> nn.Sequential:
    """3-layer MLP mapping [6 joints, marker x, y, sin(yaw), cos(yaw), t_norm] -> 6 joint targets."""
    return nn.Sequential(
        nn.Linear(11, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, 6),
    )


SOURCES: dict[str, tuple[str, ...]] = {
    "synth": ("synth",),
    "real": ("demo", "arena"),
    "hybrid": ("synth", "demo", "arena"),
}


def _pack_episode(episode: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, Y): X is joints, marker pose and normalized time; Y is the joint targets."""
    t_norm = np.linspace(0.0, 1.0, len(episode["actions"]), dtype=np.float32).reshape(-1, 1)
    return np.hstack([episode["obs"], episode["cond"], t_norm]), episode["actions"]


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
    return [_pack_episode(e) for e in loaded], synth_count, len(loaded) - synth_count


def load_checkpoint() -> tuple[nn.Sequential, dict[str, Any]]:
    """Load the saved BC policy checkpoint for inference in MuJoCo or Arena."""
    if not paths.POLICY.is_file():
        raise RuntimeError("Aún no hay política entrenada. Pulsa 'Entrenar política' primero.")
    ckpt = torch.load(paths.POLICY, map_location="cpu", weights_only=False)
    model = _build_mlp()
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict_step(
    model: nn.Sequential,
    ckpt: dict[str, Any],
    obs: np.ndarray,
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
    feat = (np.concatenate([obs.astype(np.float32), cond.astype(np.float32), t_norm]) - x_mean) / x_std
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(feat).unsqueeze(0)).squeeze(0).numpy()
    return (pred_norm * y_std + y_mean).astype(np.float32)


def train(stop: threading.Event | None = None, source: DataSource = "synth") -> dict[str, Any]:
    """Train a Behavior Cloning MLP with an 80/20 episode train/val split."""
    stop = stop or threading.Event()
    episodes, synth_count, real_count = _load_episodes(source)
    n_episodes = len(episodes)
    avg_steps = int(round(float(np.mean([len(ep[1]) for ep in episodes]))))

    rng = np.random.default_rng(42)
    order = rng.permutation(n_episodes)
    n_val = max(1, int(round(n_episodes * 0.2)))
    val_idx = order[:n_val]
    train_idx = order[n_val:]

    X_train = np.vstack([episodes[i][0] for i in train_idx]).astype(np.float32)
    Y_train = np.vstack([episodes[i][1] for i in train_idx]).astype(np.float32)
    X_val = np.vstack([episodes[i][0] for i in val_idx]).astype(np.float32)
    Y_val = np.vstack([episodes[i][1] for i in val_idx]).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = "CUDA" if device.type == "cuda" else "CPU"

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
    loss_fn = nn.MSELoss()

    n_samples = len(x_t) + len(xv_t)
    loss_history: list[float] = []
    val_loss_history: list[float] = []

    live.publish(
        {
            "policy_train": {
                "status": "running",
                "source": source,
                "epoch": 0,
                "epochs": EPOCHS,
                "loss": None,
                "val_loss": None,
                "loss_history": [],
                "val_loss_history": [],
                "device": device_name,
                "episodes_used": n_episodes,
                "synth_episodes": synth_count,
                "real_episodes": real_count,
                "frames_used": n_samples,
            }
        }
    )

    for epoch in range(1, EPOCHS + 1):
        if stop.is_set():
            break
        model.train()
        perm = torch.randperm(len(x_t), device=device)
        total = 0.0
        for start in range(0, len(x_t), BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            opt.zero_grad()
            pred = model(x_t[idx])
            loss = loss_fn(pred, y_t[idx])
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(idx)

        epoch_loss = round(total / max(1, len(x_t)), 5)
        model.eval()
        with torch.no_grad():
            val_loss = round(float(loss_fn(model(xv_t), yv_t).item()), 5)
        loss_history.append(epoch_loss)
        val_loss_history.append(val_loss)

        if epoch == 1 or epoch % 4 == 0 or epoch == EPOCHS:
            live.publish(
                {
                    "policy_train": {
                        "status": "running",
                        "source": source,
                        "epoch": epoch,
                        "epochs": EPOCHS,
                        "loss": epoch_loss,
                        "val_loss": val_loss,
                        "loss_history": loss_history,
                        "val_loss_history": val_loss_history,
                        "device": device_name,
                        "episodes_used": n_episodes,
                        "synth_episodes": synth_count,
                        "real_episodes": real_count,
                        "frames_used": n_samples,
                    }
                }
            )

    paths.DATA.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
            "avg_steps": avg_steps,
            "source": source,
        },
        paths.POLICY,
    )
    meta = {
        "source": source,
        "episodes_used": n_episodes,
        "synth_episodes": synth_count,
        "real_episodes": real_count,
        "frames_used": n_samples,
        "epochs": len(loss_history),
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "final_val_loss": val_loss_history[-1] if val_loss_history else 0.0,
        "loss_history": loss_history,
        "val_loss_history": val_loss_history,
        "device": device_name,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    paths.POLICY_META.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    live.publish(
        {
            "policy_train": {
                "status": "done",
                "source": source,
                "epoch": len(loss_history),
                "epochs": EPOCHS,
                "loss": meta["final_loss"],
                "val_loss": meta["final_val_loss"],
                "loss_history": loss_history,
                "val_loss_history": val_loss_history,
                "device": device_name,
                "episodes_used": n_episodes,
                "synth_episodes": synth_count,
                "real_episodes": real_count,
                "frames_used": n_samples,
            }
        }
    )
    return meta


def evaluate(
    stop: threading.Event | None = None,
    seed: int | None = None,
    randomization: str = "visual",
) -> dict[str, Any]:
    """Run the trained neural policy closed-loop in MuJoCo (no IK planner) and stream frames."""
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
            pred = predict_step(model, ckpt, obs[:n_joints], obs[n_joints:], step, n_steps)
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
