"""Policy commands and conversion to joint-space setpoints shared by both backends."""

import numpy as np

from .types import Targets, vector


class Commands:
    def __init__(self, policy, config):
        limits = vector(config["command_limit"], 3, "command_limit")
        self.lower = np.maximum(-limits, policy.command_ranges[:, 0])
        self.upper = np.minimum(limits, policy.command_ranges[:, 1])
        self.delta = vector(config["command_slew_per_s"], 3, "command_slew_per_s") * policy.dt
        self.threshold = float(config["planar_threshold"])
        if np.any(limits <= 0) or np.any(self.delta <= 0) or not 0 <= self.threshold < np.inf:
            raise ValueError("Invalid command settings")

    def gamepad(self, axes):
        axes = np.clip(vector(axes, 3, "stick"), -1.0, 1.0)
        return axes * np.where(axes < 0, -self.lower, self.upper)

    def check(self, requested):
        v = vector(requested, 3, "velocity command").copy()
        if np.any(v < self.lower) or np.any(v > self.upper):
            raise ValueError(f"Command outside allowed range {self.lower} to {self.upper}")
        if np.linalg.norm(v[:2]) <= self.threshold:
            v[:2] = 0.0
        return v

    def update(self, current, requested):
        current += np.clip(self.check(requested) - current, -self.delta, self.delta)


def postprocess(policy, actions, ratio):
    q = np.clip(policy.default_joint_positions + policy.action_scale * actions[:26], *policy.position_clip)
    ff = ratio * policy.factor * policy.torque_limits * np.tanh(actions[26:])
    return Targets(vector(q, 26, "position target"), vector(ff, 26, "feedforward"))


def postprocess_position(policy, actions, ratio):
    """Convert nominal plus mass-gated position residual actions into a PD target."""
    q = policy.default_joint_positions + policy.action_scale * actions[:26]
    residual = ratio * policy.factor * np.tanh(actions[26:])
    q = np.clip(q + residual, *policy.position_clip)
    return Targets(vector(q, 26, "position target"), np.zeros(26, dtype=np.float64))
