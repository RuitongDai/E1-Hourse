"""First-episode reductions and tabular results. Rates use [0, 1]."""

import csv
import os
from pathlib import Path

import numpy as np

RMS = {
    "velocity_sq": "velocity_rmse_mps", "yaw_sq": "yaw_rmse_radps",
    "height_error_sq": "height_rmse_m", "pitch_sq": "pitch_rms_deg", "roll_sq": "roll_rms_deg",
    "roll_rate_sq": "roll_rate_rms_radps", "pitch_rate_sq": "pitch_rate_rms_radps",
    "vertical_acc_sq": "vertical_acc_rms_mps2",
}
GROUP = ("vx", "vy", "yaw", "payload_kg", "mode")


def reduce_batch(sums, peak, lengths, failed, horizon, dt, decimation, velocity_tol, yaw_tol):
    """Return per-world scalars and per-world, per-joint arrays for the observed prefix."""
    if np.any(lengths <= 0) or np.any(lengths > horizon):
        raise ValueError("Invalid first-episode lengths")
    if not all(np.isfinite(x).all() for x in [peak, *sums.values()]):
        raise ValueError("Non-finite telemetry in an active episode")
    body = {k: x / lengths for k, x in sums.items() if x.ndim == 1}
    joints = {k: x / (lengths[:, None] * decimation) for k, x in sums.items() if x.ndim == 2}
    for src, dest in RMS.items():
        body[dest] = np.sqrt(body.pop(src))
    variance = body["height_rmse_m"] ** 2 - (body["height_m"] - 0.658) ** 2
    body["height_std_mm"] = np.sqrt(np.maximum(variance, 0)) * 1000
    contacts = body.pop("contacts")
    body["duty_factor"] = contacts / 4
    body["foot_slip_mps"] = np.divide(body.pop("slip"), contacts, out=np.full_like(contacts, np.nan),
                                       where=contacts > 0)
    body["joint_rmse_rad"] = np.sqrt(joints["joint_error_sq"].mean(1))
    joints["tracking_rmse_rad"] = np.sqrt(joints.pop("joint_error_sq"))
    # Use the same precision for aggregation before and after CSV round trips.
    joints["peak_utilization"] = peak.astype(np.float64)
    body["peak_utilization"] = joints["peak_utilization"].max(1)
    body["power_abs_w"] = joints["power_abs_w"].sum(1)
    for key in ("residual_abs_nm", "over_limit_rate", "utilization"):
        body[key] = joints[key].mean(1)
    survived = (lengths == horizon) & ~failed
    success = survived & (body["velocity_rmse_mps"] < velocity_tol) & (body["yaw_rmse_radps"] < yaw_tol)
    body.update(steps=lengths, duration_s=dt * lengths, survived=survived.astype(int), success=success.astype(int))
    return body, joints


def write_csv(path: Path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: "" if isinstance(v, (float, np.floating)) and np.isnan(v) else v
                          for k, v in row.items()} for row in rows)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def read_csv(path: Path):
    def parse(key, value):
        if key in ("mode", "joint"):
            return value
        if key in ("env_id", "seed", "steps", "survived", "success", "episodes", "completed"):
            return int(value)
        return float(value or "nan")

    with path.open(newline="") as stream:
        return [{k: parse(k, v) for k, v in row.items()} for row in csv.DictReader(stream)]


def summarize(episodes):
    """Use every trial as denominator, but never let short failures inflate gait quality."""
    groups = {}
    for row in episodes:
        groups.setdefault(tuple(row[k] for k in GROUP), []).append(row)
    rows = []
    for key, trials in groups.items():
        ok = [r for r in trials if r["survived"]]
        row = dict(zip(GROUP, key))
        row.update(episodes=len(trials), completed=len(ok), survival_rate=len(ok) / len(trials),
                   success_rate=np.mean([r["success"] for r in trials]),
                   mean_duration_s=np.mean([r["duration_s"] for r in trials]))
        for field in trials[0]:
            if field in GROUP or field in ("env_id", "seed", "steps", "duration_s", "survived", "success"):
                continue
            values = [r[field] for r in ok if np.isfinite(r[field])]
            row[field] = np.mean(values) if values else np.nan
        rows.append(row)
    return rows
