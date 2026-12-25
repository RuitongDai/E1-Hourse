"""Deterministic P1 + P2 inference. All history belongs to the caller."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

NOMINAL = (Path(__file__).resolve().parents[2] /
           "source/e1_hourse/assets/E1_Quadruped/policies/walk/policy_9999.pt")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CombinedPolicy(nn.Module):
    """116 already preprocessed inputs to 52 raw actions, in policy joint order."""

    def __init__(self, nominal, payload):
        super().__init__()
        self.nominal = nominal
        self.payload = payload

    def forward(self, obs):
        base_obs = obs[:, :89]
        base = self.nominal(base_obs)
        # The last 27 columns are previous *raw* P2 action, then normalized mass.
        payload = self.payload(torch.cat((base_obs, base, obs[:, 89:]), dim=1))
        return torch.cat((base, payload), dim=1)


def mlp(weights, input_dim, hidden):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_dim, width), nn.ELU()))
        input_dim = width
    layers.append(nn.Linear(input_dim, 26))
    model = nn.Sequential(*layers)
    state = {k.removeprefix("mlp."): v for k, v in weights.items() if k != "distribution.std_param"}
    model.load_state_dict(state, strict=True)
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite actor weights")
    return model.eval().requires_grad_(False)


def load_models(checkpoint, nominal_path, cfg):
    """Use only the deterministic actor weights. Keep the original P1 as an independent reference."""
    source = cfg["source"]
    for path, key in [(nominal_path, "nominal_sha256"), (checkpoint, "checkpoint_sha256")]:
        if sha256(path) != source[key]:
            raise ValueError(f"Source hash mismatch: {path}")
    nominal = torch.jit.load(str(nominal_path), map_location="cpu").eval()
    base = mlp(nominal.state_dict(), 89, [512, 256, 128])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    payload = mlp(state["actor_state_dict"], 142, source["payload_hidden_dims"])
    return CombinedPolicy(base, payload).eval(), nominal


def postprocess(actions, mass_ratio, cfg):
    """Reference for the external position target and feedforward conversion, before PD."""
    scale = np.asarray(cfg["action_scale"], dtype=np.float32)
    default = np.asarray(cfg["default_joint_positions"], dtype=np.float32)
    limits = np.asarray(cfg["torque_limits"], dtype=np.float32)
    target = np.clip(default + actions[..., :26] * scale, *cfg["control"]["position_clip"])
    ratio = np.clip(np.asarray(mass_ratio, dtype=np.float32), 0, 1)
    residual = ratio * cfg["payload"]["residual_torque_scale"] * limits * np.tanh(actions[..., 26:])
    return target, residual


def postprocess_position(actions, mass_ratio, cfg):
    """Convert raw P1 plus position-residual actions into a PD target."""
    scale = np.asarray(cfg["action_scale"], dtype=np.float32)
    default = np.asarray(cfg["default_joint_positions"], dtype=np.float32)
    ratio = np.clip(np.asarray(mass_ratio, dtype=np.float32), 0, 1)
    residual = ratio * cfg["payload"]["residual_position_scale"] * np.tanh(actions[..., 26:])
    target = default + actions[..., :26] * scale + residual
    target = np.clip(target, *cfg["control"]["position_clip"])
    feedforward = np.zeros_like(target, dtype=np.float32)
    return target, feedforward
