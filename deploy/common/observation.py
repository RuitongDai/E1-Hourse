"""Reconstruct the combined ONNX input from the exported training configuration."""

import math

import numpy as np

from .types import vector


class Observation:
    def __init__(self, cfg):
        shape = cfg["policy"]["input_shape"]
        if shape not in ([1, 114], [1, 116]):
            raise ValueError("Expected a combined policy [1,116] or legacy [1,114]")
        self.width = shape[1]
        self.clock = cfg.get("gait_clock")
        if self.width == 116:
            if not isinstance(self.clock, dict) or set(self.clock) != {
                "frequency",
                "linear_threshold",
                "angular_threshold",
            }:
                raise ValueError("Missing Walk gait_clock parameters")
            if not (
                0 < self.clock["frequency"] < math.inf
                and all(0 <= self.clock[k] < math.inf for k in ("linear_threshold", "angular_threshold"))
            ):
                raise ValueError("Invalid gait_clock parameters")
            ranges = cfg["command_ranges"]
        else:
            if self.clock is not None:
                raise ValueError("Legacy model cannot use gait_clock")
            ranges = cfg.get("command_ranges", [[-1.0, 1.0]] * 3)
        self.ranges = np.asarray(ranges, dtype=float)
        if (
            self.ranges.shape != (3, 2)
            or not np.isfinite(self.ranges).all()
            or np.any(self.ranges[:, 0] >= 0)
            or np.any(self.ranges[:, 1] <= 0)
        ):
            raise ValueError("Expected signed vx, vy and yaw command_ranges")

        fields = [
            ("base_ang_vel", 3),
            ("projected_gravity", 3),
            ("velocity_commands", 3),
            ("joint_pos", 26),
            ("joint_vel", 26),
            ("last_nominal_action", 26),
        ]
        if self.clock:
            fields.append(("gait_clock", 2))
        fields.extend([("last_payload_action", 26), ("mass_ratio", 1)])
        if set(cfg["observation"]) != set(dict(fields)):
            raise ValueError("Observation terms do not match model input")
        self.scale = np.empty(self.width)
        self.low, self.high = np.full(self.width, -np.inf), np.full(self.width, np.inf)
        start = 0
        for name, width in fields:
            term = cfg["observation"][name]
            end = start + width
            if term["indices"] != [start, end]:
                raise ValueError(f"Unexpected observation order at {name}")
            self.scale[start:end] = term["scale"]
            if term["clip"] is not None:
                self.low[start:end], self.high[start:end] = vector(term["clip"], 2, name)
            start = end
        maximum = cfg["payload"]["max_mass"]
        if not (
            np.isfinite(self.scale).all()
            and np.all(self.low <= self.high)
            and np.isclose(self.scale[-1] * maximum, 1.0)
            and self.low[-1] == 0
            and self.high[-1] == maximum
        ):
            raise ValueError("Invalid observation scaling or clipping")
        self.dt = float(cfg["control"]["policy_dt"])

    def gait(self, step, command):
        if not self.clock:
            return ()
        if (
            math.hypot(*command[:2]) <= self.clock["linear_threshold"]
            and abs(command[2]) <= self.clock["angular_threshold"]
        ):
            return (0.0, 0.0)
        angle = math.tau * ((step * self.dt * self.clock["frequency"]) % 1.0)
        return (math.sin(angle), math.cos(angle))

    def build(self, step, gyro, gravity, command, q_rel, dq_rel, history, mass):
        raw = np.concatenate(
            (
                gyro,
                gravity,
                command,
                q_rel,
                dq_rel,
                history[:26],
                self.gait(step, command),
                history[26:],
                [mass],
            )
        )
        vector(raw, self.width, "observation")
        obs = (np.clip(raw, self.low, self.high) * self.scale).astype(np.float32)
        if not np.isfinite(obs).all():
            raise ValueError("Non-finite policy input")
        return obs
