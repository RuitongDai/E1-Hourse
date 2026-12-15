"""Position targets from P1 and bounded feedforward from the PPO action."""

import torch

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass, index_fill_

from e1_hourse.assets.e1_quadruped import E1_QUADRUPED_JOINT_NAMES
from e1_hourse.assets.e1_quadruped_payload import NOMINAL_POLICY_PATH

from .nominal_policy import FrozenNominalPolicy


class PayloadResidualAction(JointPositionAction):
    """Apply both targets on every physics step. IdealPDActuator sums and clips them."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if tuple(self._joint_names) != E1_QUADRUPED_JOINT_NAMES:
            raise ValueError("Payload action must use the 26 joints in nominal policy order")
        if not 0 <= cfg.residual_torque_scale <= 1 or cfg.max_payload_mass <= 0:
            raise ValueError("Expected a torque fraction in [0, 1] and positive mass normalization")
        self.nominal = FrozenNominalPolicy(cfg.nominal_policy_path, self.num_envs, self.device)
        if cfg.nominal_policy_sha256 != self.nominal.sha256:
            raise ValueError(f"Nominal policy SHA256 mismatch for {cfg.nominal_policy_path}")
        self.payload_id = self._asset.body_names.index("payload_link")
        self.torque_limits = self._asset.data.joint_effort_limits.torch[:, self._joint_ids].clone()
        if not torch.all(torch.isfinite(self.torque_limits) & (self.torque_limits > 0)):
            raise ValueError("Invalid joint effort limits")
        self.residual_torque = torch.zeros_like(self.raw_actions)
        self.previous_residual_torque = torch.zeros_like(self.raw_actions)

    @property
    def mass_ratio(self):
        mass = self._asset.data.body_mass.torch[:, self.payload_id : self.payload_id + 1]
        # The Isaac Lab mass event clamps a requested zero to its physics floor.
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
        return self.processed_actions - self._asset.data.joint_pos.torch[:, self._joint_ids]

    def process_actions(self, actions):
        if self.nominal.observation is None:
            raise RuntimeError("Compute the payload observation before stepping the environment")
        # Reuse P1 scale, offset and position clipping, but expose PPO's raw residual as history.
        super().process_actions(self.nominal.current)
        self._raw_actions.copy_(actions)
        self.previous_residual_torque.copy_(self.residual_torque)
        self.residual_torque.copy_(
            self.mass_ratio * self.cfg.residual_torque_scale * self.torque_limits * torch.tanh(actions)
        )
        self.nominal.advance()

    def apply_actions(self):
        command = self._asset.actuators.target_command
        command.set_position_index(value=self.processed_actions, joint_ids=self._joint_ids)
        command.set_effort_index(value=self.residual_torque, joint_ids=self._joint_ids)

    def reset(self, env_ids=None):
        super().reset(env_ids)
        self.nominal.reset(env_ids)
        for buffer in (self._processed_actions, self.residual_torque, self.previous_residual_torque):
            index_fill_(buffer, env_ids, 0.0)


@configclass
class PayloadResidualActionCfg(JointPositionActionCfg):
    class_type: type = PayloadResidualAction
    nominal_policy_path: str = str(NOMINAL_POLICY_PATH)
    nominal_policy_sha256: str = "b595586cad87b01d9ae1e4100ae5f5d04baa36e69a91dad16733a929cdd3a302"
    max_payload_mass: float = 80.0
    residual_torque_scale: float = 0.5
