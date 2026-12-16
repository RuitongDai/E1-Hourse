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
        self.algorithm.class_name = "e1_hourse.tasks.locomotion.agents.payload_ppo:PayloadPPO"
        # Entropy is computed before tanh, where large noise can saturate the residual.
        self.algorithm.entropy_coef = 1e-4
        self.actor = RslRlMLPModelCfg(
            hidden_dims=[256, 128, 64],
            activation="elu",
            obs_normalization=False,
            distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.3, std_range=(0.05, 0.5)),
        )
