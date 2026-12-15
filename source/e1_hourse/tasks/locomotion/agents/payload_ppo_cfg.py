"""PPO owns only the residual actor and its critic."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from .rsl_rl_ppo_cfg import E1QuadrupedFlatPPORunnerCfg


@configclass
class E1QuadrupedPayloadPPORunnerCfg(E1QuadrupedFlatPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = "e1_quadruped_payload_flat"
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        self.actor = RslRlMLPModelCfg(
            hidden_dims=[256, 128, 64],
            activation="elu",
            obs_normalization=False,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3),
        )
