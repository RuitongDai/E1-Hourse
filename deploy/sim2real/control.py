"""The only path that writes to controllers. Constructed exclusively for explicit --control."""

import sys
from time import monotonic

import numpy as np
from droidup.api.droidup_msg_pb2 import DroidCommandRequest

from deploy.common.types import vector

from .robot import call


class MotorOutput:
    def __init__(self, robot, config):
        self.robot = robot
        self.feedforward_verified = config.get("feedforward_verified") is True
        self.drive = {k: vector(config["drive"][k], 13, k) for k in ("kp", "kd", "max_torque")}
        self.modes = {}
        for name, mapping in robot.mappings.items():
            mode = robot.settings[name].get("position_mode", robot.settings["position_mode"])
            if type(mode) is not int or mode != 1:
                raise ValueError(f"{name}: this deployment expects E1 position_mode 1")
            self.modes[name] = mode
            p = robot.policy
            for key, values in (("kp", p.stiffness), ("kd", p.damping), ("max_torque", p.torque_limits)):
                if np.any(self.drive[key] <= 0) or not np.allclose(self.drive[key], values[mapping.ids]):
                    raise ValueError(f"{name}: check drive profile against policy {key}")
            if mapping.encode(p.default_joint_positions, np.zeros(26))[2]:
                raise ValueError(f"{name}: default posture outside device limits")
        self.max_age = config["feedback_max_age_s"]
        self.armed = False
        self.last_q = None

    def _message(self, name, position, torque, damping):
        return DroidCommandRequest(
            mode=[self.modes[name]] * 13,
            ens=[1] * 13,
            position=position,
            velocity=[0.0] * 13,
            torque=[0.0] * 13 if damping else torque,
            kp=[0.0] * 13 if damping else self.drive["kp"],
            kd=self.drive["kd"],
            max_torque=self.drive["max_torque"],
        )

    def send(self, row, damping, tick):
        if not row["advanced"]:
            raise RuntimeError("Waiting for all feedback clocks to advance")
        if not self.feedforward_verified and any(row["feedforward"]):
            raise RuntimeError("Unexpected feedforward without firmware confirmation")
        self.last_q = np.array(row["q"])
        if not self.armed:
            for name, mapping in self.robot.mappings.items():
                if mapping.encode(self.last_q, np.zeros(26))[2]:
                    raise ValueError(f"{name}: initial feedback outside device limits, check mapping")
        requests = {
            name: self._message(name, part["target"], part["feedforward"], damping)
            for name, part in row["modules"].items()
        }
        for name, req in requests.items():
            remaining = self.max_age - (monotonic() - tick)
            if remaining <= 0:
                raise RuntimeError("Missed feedback deadline before transmission")
            self.armed = True
            start = monotonic()
            row["modules"][name]["attempted"] = True
            call(
                self.robot.stubs[name].SetLegCommand,
                req,
                min(self.robot.timeout, remaining),
                f"{name} SetLegCommand",
            )
            row["modules"][name]["write_ms"] = (monotonic() - start) * 1000
            row["modules"][name]["sent"] = True

    def close(self):
        # A missing acknowledgement can mean the command arrived. Try both modules independently.
        if self.armed:
            for name, mapping in self.robot.mappings.items():
                try:
                    pos, ff, _ = mapping.encode(self.last_q, np.zeros(26))
                    req = self._message(name, pos, ff, True)
                    call(self.robot.stubs[name].SetLegCommand, req, self.robot.timeout, name)
                except (OSError, RuntimeError, ValueError, TypeError) as error:
                    print(f"[ERROR] {name} damping not acknowledged: {error}", file=sys.stderr)
            self.armed = False
