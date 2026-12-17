"""Fit A1 (knee mean), A2 (joint errors) or A3 (multi-signal) from stationary episodes."""

import numpy as np

from deploy.common.estimation.features import static_features

from ..data.dataset import metrics


def fit(groups, sig, method, length=50):
    knees = [i for i, name in enumerate(sig["joint_names"]) if name.endswith("_knee_joint")]
    if len(knees) != 4:
        raise ValueError("Expected four E1 knees")
    data = {}
    for key, episodes in groups.items():
        samples = [
            (static_features(x[~m][-length:], method, knees), y)
            for x, y, m in episodes
            if np.count_nonzero(~m) >= length
        ]
        if not samples:
            raise ValueError(f"Missing {length} stationary frames per episode in {key}")
        x, y = zip(*samples, strict=True)
        data[key] = np.stack(x), np.array(y)
    x, y = data["train"]
    center = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-6)
    normalized = (x - center) / scale
    best = None
    for penalty in [0.0] if method == "knee" else [0.01, 0.1, 1.0, 10.0, 100.0]:
        gram = normalized.T @ normalized + penalty * np.eye(x.shape[1])
        coef = np.linalg.solve(gram, normalized.T @ (y - y.mean())) / scale
        intercept = float(y.mean() - center @ coef)
        val, truth = data["validation"]
        error = metrics(np.clip(val @ coef + intercept, 0, sig["max_mass"]) - truth)
        if best is None or error["mae_kg"] < best["validation"]["mae_kg"]:
            best = {
                "signature": sig,
                "method": method,
                "knees": knees,
                "window": length,
                "coef": coef.tolist(),
                "intercept": intercept,
                "penalty": penalty,
                "validation": error,
            }
    test, truth = data["test"]
    best["test"] = metrics(np.clip(test @ best["coef"] + best["intercept"], 0, sig["max_mass"]) - truth)
    return best
