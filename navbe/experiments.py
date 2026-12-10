"""One experiment from a YAML file: generate data, train, evaluate, record.

    uv run python -m navbe run configs/experiments/so101_bc.yaml

The same file gives the same data and, on the same machine, the same results.
"""

from __future__ import annotations

import json
import math
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from navbe import dataset, motion, policy, runs
from navbe.env import NavbeEnv
from navbe.synth import episode_seed

DATA_STREAM, EVAL_STREAM = 0, 1  # keep evaluation scenes apart from training scenes
_env: NavbeEnv | None = None


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95 % confidence interval of a success rate."""
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _worker_env(randomization: str) -> NavbeEnv:
    """One environment per process, rebuilt only when the level changes."""
    global _env
    if _env is None or _env.randomization != randomization:
        _env = NavbeEnv(randomization)
    return _env


def _demonstrate(job: tuple[int, str]) -> dict[str, Any] | None:
    """Run the scripted expert on one seed. None when the marker is out of reach."""
    seed, randomization = job
    env = _worker_env(randomization)
    obs, _ = env.reset(seed=seed)
    try:
        frames = env.expert_plan()
    except RuntimeError:
        return None
    env.max_steps = len(frames)
    states, actions = [], []
    for frame in frames:
        action = np.array([frame[f"{name}.pos"] for name in motion.JOINTS], dtype=np.float32)
        states.append(obs[: len(motion.JOINTS)])
        actions.append(action)
        obs, _, _, _, info = env.step(action)
    return {
        "seed": seed, "obs": np.array(states), "actions": np.array(actions),
        "marker_pose": env.marker_pose, "success": info["success"], "params": env.params,
    }


def _try_policy(job: tuple[int, str, str]) -> bool:
    """Run a saved policy on one seed and return whether it succeeded."""
    seed, randomization, checkpoint = job
    model, ckpt = policy.load_checkpoint(Path(checkpoint))
    env = _worker_env(randomization)
    n_steps = int(ckpt["avg_steps"])
    env.max_steps = n_steps
    obs, _ = env.reset(seed=seed)
    for step in range(n_steps):
        obs, _, _, _, info = env.step(
            policy.predict_step(model, ckpt, obs[len(motion.JOINTS) :], step, n_steps)
        )
    return info["success"]


def run(config_file: Path, workers: int = 8) -> Path:
    """Execute one experiment and return its run folder."""
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    folder = runs.new_run(config["name"])
    data_cfg, eval_cfg = config["data"], config["eval"]

    with Pool(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        print(f"[1/3] generando {data_cfg['episodes']} episodios ({data_cfg['randomization']})", flush=True)
        jobs = [(episode_seed(seed, DATA_STREAM, i), data_cfg["randomization"]) for i in range(data_cfg["episodes"])]
        for i, episode in enumerate(pool.map(_demonstrate, jobs)):
            if episode is None:
                continue
            dataset.add_episode(
                f"synth-{i:05d}", "synth", episode["obs"], episode["actions"], episode["marker_pose"],
                episode["success"], root=folder / "dataset", seed=episode["seed"],
                randomization=data_cfg["randomization"], params=episode["params"],
            )
        episodes = [policy.pack_episode(e) for e in dataset.load(("synth",), root=folder / "dataset")]
        print(f"      {len(episodes)} exitosos", flush=True)

        print("[2/3] entrenando", flush=True)
        ckpt, training = policy.fit(episodes, seed=seed, epochs=config["train"]["epochs"])
        checkpoint = folder / "policy.pt"
        torch.save(ckpt, checkpoint)

        print("[3/3] evaluando", flush=True)
        evaluation = {}
        for level in eval_cfg["randomization"]:
            jobs = [(episode_seed(seed, EVAL_STREAM, i), level, str(checkpoint)) for i in range(eval_cfg["episodes"])]
            wins = sum(pool.map(_try_policy, jobs))
            low, high = wilson(wins, len(jobs))
            evaluation[level] = {
                "episodes": len(jobs), "successes": wins,
                "success_rate": round(wins / len(jobs), 3), "ci95": [round(low, 3), round(high, 3)],
            }
            print(f"      {level}: {wins}/{len(jobs)} = {wins / len(jobs):.0%}  (IC95 {low:.0%} a {high:.0%})", flush=True)

    runs.write_manifest(
        folder,
        config=config,
        data={"successful_episodes": len(episodes), "attempted": data_cfg["episodes"], "sha256": runs.data_hash(episodes)},
        training={k: training[k] for k in ("final_loss", "final_val_loss", "epochs", "device")},
        evaluation=evaluation,
        checkpoint=checkpoint.name,
    )
    (folder / "loss.json").write_text(
        json.dumps({k: training[k] for k in ("loss_history", "val_loss_history")}), encoding="utf-8"
    )
    print(f"run guardado en {folder}")
    return folder
