"""Shared gamepad events, standing transitions and gait control at policy frequency."""

import math
from enum import Enum

import numpy as np

from .controller import Commands
from .policy import Policy
from .types import Targets


class State(Enum):
    IDLE = "IDLE"
    STANDING = "STANDING"
    STANDBY = "STANDBY"
    LOCOMOTION = "LOCOMOTION"
    DAMPING = "DAMPING"
    EXIT = "EXIT"


class Controller:
    def __init__(self, policy: Policy, config, estimator=None):
        self.estimator = estimator
        self.policy = policy
        self.commands = Commands(policy, config)
        stand, ramp = float(config["stand_duration_s"]), float(config["action_ramp_s"])
        if not (0 < stand < math.inf and 0 <= ramp < math.inf):
            raise ValueError("Invalid standing or ramp time")
        self.stand_steps = math.ceil(stand / policy.dt)
        self.ramp_steps = math.ceil(ramp / policy.dt)
        self.command = np.zeros(3)
        self.state = State.IDLE
        self.reset()

    @property
    def ready(self):
        return self.estimator is None or self.estimator.ready

    def reset(self):
        self._enter(State.IDLE)

    def _enter(self, state):
        self.state = state
        self.steps = 0
        self.command.fill(0)
        self.policy.reset()
        if self.estimator is not None and state != State.LOCOMOTION:
            self.estimator.reset()
            self.policy.set_mass(0.0)

    def check_command(self, requested):
        return self.commands.check(requested)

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
        elif self.state == State.STANDBY:
            start = "start" in events
            if self.estimator is not None:
                start = self.estimator.standby(feedback, start)
                self.policy.set_mass(self.estimator.kg)
            if start:
                self._enter(State.LOCOMOTION)

        p = self.policy
        home = p.default_joint_positions
        if self.state == State.IDLE:
            return None
        if self.state == State.DAMPING:
            return Targets(q, np.zeros_like(q))
        if self.state == State.STANDING:
            self.steps += 1
            blend = 0.5 * (1 - math.cos(math.pi * self.steps / self.stand_steps))
            if self.steps == self.stand_steps:
                self._enter(State.STANDBY)
            return Targets(self.start_q + blend * (home - self.start_q), np.zeros_like(q))
        if self.state == State.STANDBY:
            return Targets(home, np.zeros_like(q))

        self.commands.update(self.command, requested)
        if self.estimator is not None:
            self.estimator.moving(feedback, self.command)
            p.set_mass(self.estimator.kg)
        target, ff = p.infer(gyro, gravity, self.command, q, dq)
        alpha = min(1.0, self.steps / self.ramp_steps) if self.ramp_steps else 1.0
        self.steps += 1
        targets = Targets(home + alpha * (target - home), alpha * ff)
        if self.estimator is not None:
            self.estimator.last = targets
        return targets
