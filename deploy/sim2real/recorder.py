"""Exclusive JSONL logs and loop timing for real feedback and shadow inference."""

import json
from time import monotonic

import numpy as np


class Recorder:
    def __init__(self, stream, mode, period):
        self.stream = stream
        self.mode = mode
        self.period = period
        self.count = self.overruns = 0
        self.worst = self.total = 0.0
        self.start = monotonic()

    def add(self, tick, row):
        row.update(mode=self.mode, time_s=tick - self.start, processing_ms=(monotonic() - tick) * 1000)
        if self.stream:
            self.stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            self.stream.flush()
        duration = monotonic() - tick
        self.worst = max(self.worst, duration)
        self.total += duration
        self.count += 1
        self.overruns += int(duration > self.period)

    def report(self):
        if self.count:
            print(
                f"[RESULT] frames={self.count} work_ms={1000 * self.total / self.count:.2f} "
                f"max_ms={1000 * self.worst:.2f} over_budget={self.overruns}"
            )
            if self.count > 1:
                print(f"[RATE] {self.count / max(monotonic() - self.start, 1e-9):.1f} Hz")


def preview(robot, row, target, ff):
    policy = robot.policy
    if not (
        np.isfinite(target).all() and np.isfinite(ff).all() and np.all(np.abs(ff) <= policy.torque_limits)
    ):
        raise ValueError("Invalid controller output")
    row.update(
        obs=policy.obs.tolist(),
        raw_actions=policy.history.tolist(),
        target=target.tolist(),
        feedforward=ff.tolist(),
        max_error_rad=float(np.max(np.abs(target - row["q"]))),
    )
    mapped = np.empty(26)
    for name, mapping in robot.mappings.items():
        pos, torque, clipped = mapping.encode(target, ff)
        mapped[mapping.ids] = mapping.sign * pos + mapping.offset
        row["modules"][name].update(
            target=pos.tolist(), feedforward=torque.tolist(), clipped_indices=clipped, sent=False
        )
    row["mapped_target"] = mapped.tolist()
