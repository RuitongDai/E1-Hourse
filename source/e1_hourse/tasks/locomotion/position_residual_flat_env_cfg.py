"""P2 flat terrain with a position residual and frozen P1 Walk policy."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from . import mdp
from .payload_flat_env_cfg import E1QuadrupedPayloadFlatEnvCfg


@configclass
class E1QuadrupedPayloadPositionFlatEnvCfg(E1QuadrupedPayloadFlatEnvCfg):
    """Payload task whose residual changes the position target before PD control."""

    def __post_init__(self):
        super().__post_init__()

        position = self.actions.joint_pos
        self.actions.joint_pos = mdp.PayloadPositionResidualActionCfg(
            asset_name="robot",
            joint_names=self.joint_names,
            preserve_order=True,
            scale=position.scale,
            clip=position.clip,
            use_default_offset=True,
            residual_position_scale=0.15,
            max_payload_mass=100.0,
        )

        # The position task does not use the torque-residual regularizers.
        self.rewards.residual_torque_l2 = None
        self.rewards.residual_torque_rate_l2 = None
        self.rewards.residual_position_l2 = RewTerm(
            func=mdp.residual_position_l2,
            weight=-0.05,
        )
        self.rewards.residual_position_rate_l2 = RewTerm(
            func=mdp.residual_position_rate_l2,
            weight=-0.10,
        )
