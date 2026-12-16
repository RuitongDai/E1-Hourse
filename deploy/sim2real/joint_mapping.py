"""Convert between the two E1 modules and the joint order in the exported policy."""

from dataclasses import dataclass
from math import cos, sin

import numpy as np

from deploy.common.policy import vector

MODULES = ("front", "rear")
MOTORS = {
    "mhp": "hip_pitch",
    "mhr": "hip_roll",
    "mhy": "hip_yaw",
    "mkp": "knee",
    "map": "ankle_pitch",
    "mar": "ankle_roll",
}


def joint_name(module, motor):
    if motor == "mwr":
        return module + "_waist_yaw_joint"
    side = {"L": "left", "R": "right"}[motor[-1]]
    return f"{module}_{side}_{MOTORS[motor[:-1]]}_joint"


@dataclass
class Mapping:
    ids: np.ndarray
    sign: np.ndarray
    offset: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def from_device(cls, settings, module, names, device):
        motors = settings["sdk_order"]
        if len(motors) != 13 or len(set(motors)) != 13 or list(device.joint_name) != motors:
            raise ValueError(f"{module}: SDK joint names or order mismatch")
        cfg = settings[module]
        ids = [names.index(joint_name(module, m)) for m in motors]
        if ids != cfg["policy_indices"]:
            raise ValueError(f"{module}: policy_indices disagree with joint names")
        inverted = cfg.get("inverted_joints", [])
        offsets = cfg.get("joint_offsets_rad", {})
        if not (set(inverted) | set(offsets)).issubset(motors) or len(set(inverted)) != len(inverted):
            raise ValueError(f"{module}: invalid inversion or offset names")
        sign = np.array([-1 if m in inverted else 1 for m in motors])
        offset = vector([offsets.get(m, 0.0) for m in motors], 13, "joint_offsets_rad")
        lower = np.deg2rad(vector(device.pmin, 13, "pmin"))
        upper = np.deg2rad(vector(device.pmax, 13, "pmax"))
        if np.any(lower >= upper):
            raise ValueError(f"{module}: invalid SDK joint limits")
        return cls(np.asarray(ids), sign, offset, lower, upper)

    def decode(self, state, q, dq):
        q[self.ids] = self.sign * vector(state.position, 13, "position") + self.offset
        dq[self.ids] = self.sign * vector(state.velocity, 13, "velocity")

    def encode(self, target, feedforward):
        raw = self.sign * (target[self.ids] - self.offset)
        # Offsets belong only to positions. Torques and velocities share the joint direction.
        limited = np.clip(raw, self.lower, self.upper)
        return limited, self.sign * feedforward[self.ids], np.flatnonzero(raw != limited).tolist()


def rear_imu(state):
    """Rear IMU frame and Euler convention from the previous E1 deployment."""
    roll, pitch, _ = vector(state.imu_euler, 3, "rear IMU Euler angles")
    wx, wy, wz = vector(state.imu_gyro, 3, "rear gyro")
    gyro = np.array([wz, wy, -wx])
    gravity = np.array([-cos(pitch) * cos(roll), -cos(pitch) * sin(roll), -sin(pitch)])
    return gyro, gravity
