"""Copy the old per-folder recordings into the dataset: uv run python -m navbe.migrate

Safe to run again: episodes already imported are skipped. The old folders are left as they are.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from navbe import dataset, paths


def _add_folder(folder: Path, kind: str) -> None:
    """Import one synth or demo folder."""
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    arrays = np.load(folder / "joints.npz")
    actions = arrays["actions" if "actions" in arrays else "joints"]
    obs = arrays["obs"] if "obs" in arrays else dataset.previous_action(actions)
    if kind == "synth":
        # Folders written before the seeded simulator came from the broken grasp physics:
        # kept for the record under another source, so training does not mix them in.
        source = "synth" if "seed" in meta else "synth_v0"
        success = meta.get("success", True)
    else:
        source, success = "demo", meta.get("covered")
    extra = {k: meta[k] for k in ("seed", "randomization", "params") if k in meta}
    dataset.add_episode(
        f"{kind}-{folder.name}", source, obs, actions, meta["marker_pose"],
        success=success, approved=meta.get("approved"), **extra,
    )


def main() -> None:
    """Import synth, demo and Arena folders and report what happened."""
    known = dataset.labels()
    done: Counter[str] = Counter()
    for kind, root in (("synth", paths.SYNTH), ("demo", paths.DEMOS), ("arena", paths.TRIALS)):
        if not root.is_dir():
            continue
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            episode_id = folder.name if kind == "arena" else f"{kind}-{folder.name}"
            if episode_id in known:
                done[f"{kind}: ya estaba"] += 1
                continue
            try:
                if kind == "arena":
                    dataset.add_trial(folder)
                else:
                    _add_folder(folder, kind)
                done[f"{kind}: importado"] += 1
            except (OSError, KeyError, ValueError) as exc:
                done[f"{kind}: descartado"] += 1
                print(f"descartado {folder.name}: {exc}")
    for what, n in sorted(done.items()):
        print(f"{what}: {n}")
    labelled = dataset.labels().values()
    total = Counter(e["source"] for e in labelled)
    good = Counter(e["source"] for e in labelled if dataset.usable(e))
    print(f"dataset en {paths.DATASET}:")
    for source, n in sorted(total.items()):
        note = " (simulador anterior, no se usa para entrenar)" if source == "synth_v0" else ""
        print(f"  {source}: {n} episodios, {good[source]} exitosos o aprobados{note}")


if __name__ == "__main__":
    main()
