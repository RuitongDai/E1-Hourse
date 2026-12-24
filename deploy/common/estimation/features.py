"""Causal 50 Hz input shared by data collection and deployment, in policy joint order."""

import numpy as np

FIELDS = {
    "gyro": 3,
    "gravity": 3,
    "command": 3,
    "q": 26,
    "dq": 26,
    "last_target": 26,
    "error": 26,
    "last_ff": 26,
}
WIDTH = sum(FIELDS.values())
ERROR = slice(87, 113)
SPEED = slice(35, 61)


def features(feedback, command, last_target, last_ff):
    gyro, gravity, q, dq = feedback
    values = (gyro, gravity, command, q, dq, last_target, q - last_target, last_ff)
    if any(np.shape(x) != (n,) for x, n in zip(values, FIELDS.values(), strict=True)):
        raise ValueError("Unexpected estimator signal width")
    frame = np.concatenate(values).astype(np.float32)
    if not np.isfinite(frame).all():
        raise ValueError("Non-finite estimator input")
    return frame


def static_features(window, method, knees):
    mean = np.mean(window, axis=0, dtype=np.float64)
    if method == "knee":
        return np.array([mean[ERROR][knees].mean()])
    if method == "ridge":
        return mean[ERROR]
    if method == "multi":
        return np.concatenate([mean[ERROR], mean[:6], mean[SPEED], window[:, SPEED].std(axis=0)])
    raise ValueError(f"Unknown static method {method}")


def signature(policy):
    result = {
        "joint_names": list(policy.names),
        "policy_dt": policy.dt,
        "max_mass": policy.max_mass,
        "fields": list(FIELDS),
        "width": WIDTH,
        "actor_sha256": policy.actor_sha256,
    }
    if policy.gait_clock is not None:
        result["gait_clock"] = dict(policy.gait_clock)
    return result
