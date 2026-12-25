"""Position residual actions for the hardware-compatible payload experiment."""

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass, index_fill_

from e1_hourse.assets.e1_quadruped import E1_QUADRUPED_JOINT_NAMES
from e1_hourse.assets.e1_quadruped_payload import NOMINAL_POLICY_PATH

from .nominal_policy import FrozenNominalPolicy


class PayloadPositionResidualAction(JointPositionAction):
    """Add a bounded, mass-gated joint-position residual to the frozen P1 target."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if tuple(self._joint_names) != E1_QUADRUPED_JOINT_NAMES:
            raise ValueError("Position residual action must use the 26 joints in nominal policy order")
        if not 0 < cfg.residual_position_scale < 1 or cfg.max_payload_mass <= 0:
            raise ValueError("Expected a position scale in (0, 1) and positive mass normalization")
        self.nominal = FrozenNominalPolicy(cfg.nominal_policy_path, self.num_envs, self.device)
        if cfg.nominal_policy_sha256 != self.nominal.sha256:
            raise ValueError(f"Nominal policy SHA256 mismatch for {cfg.nominal_policy_path}")
        self.payload_id = self._asset.body_names.index("payload_link")
        self.torque_limits = self._asset.data.joint_effort_limits.torch[:, self._joint_ids].clone()
        if not torch.all(torch.isfinite(self.torque_limits) & (self.torque_limits > 0)):
            raise ValueError("Invalid joint effort limits")
        self.position_limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids].clone()
        if not torch.all(torch.isfinite(self.position_limits)):
            raise ValueError("Invalid soft joint position limits")
        self.residual_position = torch.zeros_like(self.raw_actions)
        self.previous_residual_position = torch.zeros_like(self.raw_actions)
        self._target_position = torch.zeros_like(self.raw_actions)

    @property
    def mass_ratio(self):
        mass = self._asset.data.body_mass.torch[:, self.payload_id : self.payload_id + 1]
        mass = torch.where(mass <= 1e-6, 0.0, mass)
        return (mass / self.cfg.max_payload_mass).clamp(0, 1)

    @property
    def requested_torque(self):
        return self._asset.actuators.computed_effort.torch[:, self._joint_ids]

    @property
    def applied_torque(self):
        return self._asset.actuators.applied_effort.torch[:, self._joint_ids]

    @property
    def position_error(self):
        return self.target_position - self._asset.data.joint_pos.torch[:, self._joint_ids]

    @property
    def target_position(self):
        return self._target_position

    def process_actions(self, actions):
        if self.nominal.observation is None:
            raise RuntimeError("Compute the payload observation before stepping the environment")
        # Use P1's scale, offset and raw action history for the nominal target.
        JointPositionAction.process_actions(self, self.nominal.current)
        self._raw_actions.copy_(actions)
        self.previous_residual_position.copy_(self.residual_position)
        self.residual_position.copy_(
            self.mass_ratio * self.cfg.residual_position_scale * torch.tanh(actions)
        )
        self._target_position = torch.clamp(
            self.processed_actions + self.residual_position,
            min=self.position_limits[:, :, 0],
            max=self.position_limits[:, :, 1],
        )
        self.nominal.advance()

    def apply_actions(self):
        self._asset.actuators.target_command.set_position_index(
            value=self._target_position, joint_ids=self._joint_ids
        )

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.nominal.reset(env_ids)
        for buffer in (self.residual_position, self.previous_residual_position):
            index_fill_(buffer, env_ids, 0.0)
        index_fill_(self._target_position, env_ids, 0.0)


@configclass
class PayloadPositionResidualActionCfg(JointPositionActionCfg):
    class_type: type = PayloadPositionResidualAction
    nominal_policy_path: str = str(NOMINAL_POLICY_PATH)
    nominal_policy_sha256: str = "8c15bad5ea65126744fabcd23a144849789ee69135db17e2e19fb21adac45466"
    max_payload_mass: float = 80.0
    residual_position_scale: float = 0.10
