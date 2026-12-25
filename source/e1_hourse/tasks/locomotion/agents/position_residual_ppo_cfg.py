"""PPO configuration for the position-residual P2 task."""

from isaaclab.utils import configclass

from .payload_ppo_cfg import E1QuadrupedPayloadPPORunnerCfg


@configclass
class E1QuadrupedPayloadPositionPPORunnerCfg(E1QuadrupedPayloadPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "e1_quadruped_position_residual_flat"
