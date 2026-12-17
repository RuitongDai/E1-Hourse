"""P4 inference and preprocessing. No simulator or robot SDK imports."""

import hashlib
from pathlib import Path

import numpy as np
import yaml


def vector(x, size, label):
    value = np.asarray(x, dtype=np.float64)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f"Expected {size} finite values for {label}")
    return value


class Policy:
    def __init__(self, directory: Path, mass: float):
        import onnxruntime as ort

        cfg = yaml.safe_load((directory / "policy_config.yaml").read_text())
        spec = cfg["policy"]
        path = directory / spec["onnx"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec["onnx_sha256"]:
            raise ValueError(f"ONNX hash differs from policy_config.yaml in {directory}")
        self.actor_sha256 = spec["onnx_sha256"]
        self.names = tuple(cfg["joint_names"])
        if len(set(self.names)) != 26 or len(self.names) != 26:
            raise ValueError("Expected 26 distinct policy joints")
        for name in (
            "default_joint_positions",
            "default_joint_velocities",
            "action_scale",
            "stiffness",
            "damping",
            "torque_limits",
        ):
            setattr(self, name, vector(cfg[name], 26, name))
        if np.any(self.torque_limits <= 0) or np.any(self.stiffness < 0) or np.any(self.damping < 0):
            raise ValueError("Invalid PD gains or torque limits")
        ctl = cfg["control"]
        self.dt = float(ctl["policy_dt"])
        self.physics_dt = float(ctl["physics_dt"])
        self.decimation = int(ctl["decimation"])
        if not (
            self.physics_dt > 0
            and self.decimation > 0
            and np.isclose(self.physics_dt * self.decimation, self.dt)
            and ctl["velocity_target_radps"] == 0
        ):
            raise ValueError("Invalid P4 timing or velocity target")
        self.position_clip = vector(ctl["position_clip"], 2, "position_clip")
        payload = cfg["payload"]
        maximum = payload["max_mass"]
        if not np.isfinite(maximum) or maximum <= 0:
            raise ValueError("Invalid maximum mass")
        self.max_mass = float(maximum)
        self.set_mass(mass)
        self.factor = payload["residual_torque_scale"]
        if not 0 <= self.factor <= 1:
            raise ValueError("Invalid residual torque scale")

        self.scale = np.empty(114)
        self.low, self.high = np.full(114, -np.inf), np.full(114, np.inf)
        start = 0
        for name, width in (
            ("base_ang_vel", 3),
            ("projected_gravity", 3),
            ("velocity_commands", 3),
            ("joint_pos", 26),
            ("joint_vel", 26),
            ("last_nominal_action", 26),
            ("last_payload_action", 26),
            ("mass_ratio", 1),
        ):
            term = cfg["observation"][name]
            end = start + width
            if term["indices"] != [start, end]:
                raise ValueError(f"Unexpected P4 observation order at {name}")
            self.scale[start:end] = term["scale"]
            if term["clip"] is not None:
                self.low[start:end], self.high[start:end] = term["clip"]
            start = end
        if not (
            np.isfinite(self.scale).all()
            and np.all(self.low <= self.high)
            and np.isclose(self.scale[-1] * maximum, 1.0)
            and self.low[-1] == 0
            and self.high[-1] == maximum
        ):
            raise ValueError("Invalid observation scaling or clipping")

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for ports, label, name, width in (
            (self.session.get_inputs(), "input", "obs", 114),
            (self.session.get_outputs(), "output", "actions", 52),
        ):
            if (
                len(ports) != 1
                or ports[0].shape != [1, width]
                or ports[0].name != name
                or ports[0].type != "tensor(float)"
                or spec[label + "_name"] != name
                or spec[label + "_shape"] != [1, width]
            ):
                raise ValueError(f"Expected FP32 {name} [1,{width}]")
        self.history = np.zeros(52, dtype=np.float32)
        self.obs = np.zeros(114, dtype=np.float32)
        self.infer(
            np.zeros(3),
            [0.0, 0.0, -1.0],
            np.zeros(3),
            self.default_joint_positions,
            self.default_joint_velocities,
        )
        self.reset()

    def set_mass(self, mass):
        if not 0 <= mass <= self.max_mass:
            raise ValueError(f"Expected payload in [0, {self.max_mass}] kg")
        self._mass = float(mass) if mass > 1e-6 else 0.0

    @property
    def mass(self):
        return self._mass

    @property
    def ratio(self):
        return self._mass / self.max_mass

    def reset(self):
        self.history.fill(0)
        self.obs.fill(0)

    def infer(self, gyro, gravity, command, q, dq):
        raw = np.concatenate(
            (
                gyro,
                gravity,
                command,
                q - self.default_joint_positions,
                dq - self.default_joint_velocities,
                self.history,
                [self.mass],
            )
        )
        vector(raw, 114, "observation")
        self.obs[:] = np.clip(raw, self.low, self.high) * self.scale
        actions = self.session.run(["actions"], {"obs": self.obs[None, :]})[0][0]
        self.history[:] = vector(actions, 52, "actions")
        # Both histories stay raw, including during the startup ramp and at zero mass.
        target = np.clip(self.default_joint_positions + self.action_scale * actions[:26], *self.position_clip)
        ff = float(self.obs[-1]) * self.factor * self.torque_limits * np.tanh(actions[26:])
        return target, ff
