"""Combined ONNX inference and preprocessing. No simulator or robot SDK imports."""

import hashlib
from pathlib import Path

import numpy as np
import yaml

from .controller import postprocess, postprocess_position
from .observation import Observation
from .types import vector

# Current merged P1 + P2 Walk export. Override with --policy when testing another export.
DEFAULT_POLICY = Path(__file__).resolve().parents[2] / "outputs/policies/2026-12-24_02-12-30/model_9999"


class Policy:
    def __init__(self, directory: Path, mass: float):
        cfg = yaml.safe_load((directory / "policy_config.yaml").read_text())
        self.residual_type = cfg.get("residual_type", "torque")
        if self.residual_type not in ("torque", "position"):
            raise ValueError(f"Unsupported residual type: {self.residual_type}")
        spec = cfg["policy"]
        path = directory / spec["onnx"]
        model_bytes = path.read_bytes()
        if hashlib.sha256(model_bytes).hexdigest() != spec["onnx_sha256"]:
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
            0 < self.physics_dt < np.inf
            and self.decimation == ctl["decimation"]
            and self.decimation > 0
            and np.isclose(self.physics_dt * self.decimation, self.dt)
            and ctl["velocity_target_radps"] == 0
        ):
            raise ValueError("Invalid policy timing or velocity target")
        self.position_clip = vector(ctl["position_clip"], 2, "position_clip")
        payload = cfg["payload"]
        maximum = payload["max_mass"]
        if not np.isfinite(maximum) or maximum <= 0:
            raise ValueError("Invalid maximum mass")
        self.max_mass = float(maximum)
        self.set_mass(mass)
        factor_key = "residual_torque_scale" if self.residual_type == "torque" else "residual_position_scale"
        self.factor = payload[factor_key]
        if not 0 <= self.factor <= 1:
            raise ValueError(f"Invalid {factor_key}")

        if self.position_clip[0] >= self.position_clip[1] or np.any(self.action_scale <= 0):
            raise ValueError("Invalid position clip or action scale")
        if spec["dtype"] != "float32" or spec["outputs"] != {"nominal_raw": [0, 26], "payload_raw": [26, 52]}:
            raise ValueError("Incorrect P1/P2 output order")
        self.encoder = Observation(cfg)
        self.input_size = self.encoder.width
        self.gait_clock = self.encoder.clock
        self.command_ranges = self.encoder.ranges

        self.session = None
        self.torchscript = None
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])
        except ModuleNotFoundError as error:
            # IsaacLab's training environment does not need ONNX Runtime. The
            # export package also contains TorchScript for data collection and
            # offline checks in that environment.
            try:
                import torch
            except ModuleNotFoundError:
                raise error
            torchscript = directory / spec["torchscript"]
            if not torchscript.is_file():
                raise error
            self.torchscript = torch.jit.load(str(torchscript), map_location="cpu").eval()
        if self.session is not None:
            for ports, label, name, width in (
                (self.session.get_inputs(), "input", "obs", self.input_size),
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
        self.obs = np.zeros(self.input_size, dtype=np.float32)
        self.reset()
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
        self.step = 0
        self.history.fill(0)
        self.obs.fill(0)

    def infer(self, gyro, gravity, command, q, dq):
        self.obs[:] = self.encoder.build(
            self.step,
            gyro,
            gravity,
            command,
            q - self.default_joint_positions,
            dq - self.default_joint_velocities,
            self.history,
            self.mass,
        )
        if self.session is not None:
            actions = self.session.run(["actions"], {"obs": self.obs[None, :]})[0][0]
        else:
            import torch

            actions = self.torchscript(torch.from_numpy(self.obs[None, :])).detach().cpu().numpy()[0]
        vector(actions, 52, "actions")
        converter = postprocess if self.residual_type == "torque" else postprocess_position
        targets = converter(self, actions, float(self.obs[-1]))
        # Preserve both raw outputs, even at zero mass and during the output ramp.
        self.history[:] = actions
        self.step += 1
        return targets
