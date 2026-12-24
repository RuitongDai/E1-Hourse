"""Episode-level splits and strictly causal windows for P3."""

import json
from pathlib import Path

import numpy as np

from deploy.common.estimation.features import WIDTH

DEFAULT_DATA = Path("outputs/estimation/datasets/dynamic_v1")
SPLITS = ("train", "validation", "test")


def load(root):
    metadata = json.loads((root / "metadata.json").read_text())
    groups = {}
    seen = set()
    for split in SPLITS:
        rows = []
        for path in sorted((root / split).glob("*.npz")):
            with np.load(path, allow_pickle=False) as z:
                i = int(z["episode_id"])
                x, y, moving = z["x"], float(z["actual_mass"]), z["moving"]
            if (
                i in seen
                or moving.dtype != np.bool_
                or moving.ndim != 1
                or x.shape != (len(moving), WIDTH)
                or not np.isfinite(x).all()
                or not 0 <= y <= metadata["signature"]["max_mass"]
            ):
                raise ValueError(f"Invalid or duplicate episode: {path}")
            seen.add(i)
            rows.append((x, y, moving))
        if not rows:
            raise ValueError(f"No data in {root / split}")
        groups[split] = rows
    if len(seen) != metadata["episodes"]:
        raise ValueError("Incomplete dataset")
    return groups, metadata["signature"]


def windows(rows, length, stride):
    xs = []
    ys = []
    motion = []
    for x, y, moving in rows:
        for end in range(length, len(x) + 1, stride):
            xs.append(x[end - length : end])
            ys.append(y)
            motion.append(moving[end - 1])
    if not xs or not any(motion):
        raise ValueError("Need dynamic episodes long enough for this history")
    return np.stack(xs), np.array(ys, dtype=np.float32), np.array(motion)


def metrics(error):
    e = np.abs(error)
    return {
        "n": len(e),
        "mae_kg": float(e.mean()),
        "rmse_kg": float(np.sqrt(np.mean(e**2))),
        "p95_kg": float(np.percentile(e, 95)),
        "max_kg": float(e.max()),
    }
