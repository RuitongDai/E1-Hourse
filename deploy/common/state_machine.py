"""Shared gamepad events, standing transitions and gait control at policy frequency."""

import math
from enum import Enum

import numpy as np

from .policy import Policy, vector


class State(Enum):
    IDLE = "IDLE"
    STANDING = "STANDING"
    STANDBY = "STANDBY"
    LOCOMOTION = "LOCOMOTION"
    DAMPING = "DAMPING"
    EXIT = "EXIT"


class Controller:
    def __init__(self, policy: Policy, config):
        self.policy = policy
        self.limits = vector(config["command_limit"], 3, "command_limit")
        self.delta = vector(config["command_slew_per_s"], 3, "command_slew_per_s") * policy.dt
        self.threshold = float(config["planar_threshold"])
        stand, ramp = float(config["stand_duration_s"]), float(config["action_ramp_s"])
        if (
            np.any(self.limits <= 0)
            or np.any(self.delta <= 0)
            or not (stand > 0 and ramp >= 0 and 0 <= self.threshold < np.inf)
        ):
            raise ValueError("Invalid control timing or command limits")
        self.stand_steps = math.ceil(stand / policy.dt)
        self.ramp_steps = math.ceil(ramp / policy.dt)
        self.command = np.zeros(3)
        self.state = State.IDLE
        self.reset()

    def reset(self):
        self._enter(State.IDLE)

    def _enter(self, state):
        self.state = state
        self.steps = 0
        self.command.fill(0)
        self.policy.reset()

    def tick(self, feedback, requested, events):
        """Return a position target and feedforward, or None when not commanding."""
        gyro, gravity, q, dq = feedback
        if self.state == State.EXIT or "exit" in events:
            self._enter(State.EXIT)
            return None
        if "damp" in events:
            self._enter(State.DAMPING)
        elif "stand" in events:
            self.start_q = q.copy()
            self._enter(State.STANDING)
        elif "start" in events and self.state == State.STANDBY:
            self._enter(State.LOCOMOTION)

        p = self.policy
        home = p.default_joint_positions
        if self.state == State.IDLE:
            return None
        if self.state == State.DAMPING:
            return q, np.zeros_like(q)
        if self.state == State.STANDING:
            self.steps += 1
            blend = 0.5 * (1 - math.cos(math.pi * self.steps / self.stand_steps))
            if self.steps == self.stand_steps:
                self._enter(State.STANDBY)
            return self.start_q + blend * (home - self.start_q), np.zeros_like(q)
        if self.state == State.STANDBY:
            return home, np.zeros_like(q)

        request = np.clip(vector(requested, 3, "velocity command"), -self.limits, self.limits)
        if np.linalg.norm(request[:2]) <= self.threshold:
            request[:2] = 0
        self.command += np.clip(request - self.command, -self.delta, self.delta)
        target, ff = p.infer(gyro, gravity, self.command, q, dq)
        alpha = min(1.0, self.steps / self.ramp_steps) if self.ramp_steps else 1.0
        self.steps += 1
        return home + alpha * (target - home), alpha * ff
