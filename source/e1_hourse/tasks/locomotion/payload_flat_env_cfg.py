"""P2 flat terrain, frozen E1 gait and mass-conditioned residual effort."""

from isaaclab.managers import CurriculumTermCfg, EventTermCfg, ObservationGroupCfg, SceneEntityCfg
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass, replace

from e1_hourse.assets.e1_quadruped_payload import E1_QUADRUPED_PAYLOAD_CFG

from . import mdp
from .flat_env_cfg import E1QuadrupedFlatEnvCfg


@configclass
class PayloadPolicyCfg(ObservationGroupCfg):
    payload: ObsTerm = ObsTerm(func=mdp.PayloadObservation)


@configclass
class E1QuadrupedPayloadFlatEnvCfg(E1QuadrupedFlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Explicit Isaac Lab actuators own the PD computation and pre/post-clip telemetry.
        self.sim.use_newton_actuators = False
        self.scene.robot = replace(E1_QUADRUPED_PAYLOAD_CFG, prim_path="{ENV_REGEX_NS}/Robot")

        position = self.actions.joint_pos
        self.actions.joint_pos = mdp.PayloadResidualActionCfg(
            asset_name="robot", joint_names=self.joint_names, preserve_order=True,
            scale=position.scale, clip=position.clip, use_default_offset=True,
            residual_torque_scale=0.5, max_payload_mass=100.0,
        )

        # Preserve the exact P1 term order, noise and scaling. Only its last action source changes.
        nominal = self.observations.policy
        nominal.actions.func = mdp.last_nominal_action
        self.observations.policy = PayloadPolicyCfg(enable_corruption=nominal.enable_corruption)
        self.observations.policy.payload.params["nominal"] = nominal
        self.observations.critic.payload = ObsTerm(
            func=mdp.payload_privileged,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=self.foot_link_name)},
        )

        # Use absolute kg. Never randomize the payload a second time at startup.
        self.events.randomize_rigid_body_mass_others.params["asset_cfg"].body_names = [
            r"^(?!(quadruped_base|payload_link)$).*"
        ]
        self.events.randomize_rigid_body_mass_base = EventTermCfg(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=["payload_link"]),
                "operation": "abs",
                "mass_distribution_params": (0.0, 20.0),
                "recompute_inertia": True,
            },
        )
        self.curriculum.payload_levels = CurriculumTermCfg(
            func=mdp.PayloadCurriculum,
            params={
                "target_max_payload": 100.0, "payload_increment": 10.0,
                "tracking_threshold": 0.75, "success_threshold": 0.9,
                "min_episodes": 64, "check_interval": 10000, "required_passes": 2,
            },
        )

        self.rewards.base_height_l2.weight = -20.0
        self.rewards.base_height_l2.params["target_height"] = 0.658
        self.rewards.base_pitch_l2 = RewTerm(func=mdp.base_pitch_l2, weight=-3.0)
        self.rewards.action_rate_l2.weight = 0.0
        self.rewards.residual_torque_l2 = RewTerm(func=mdp.residual_torque_l2, weight=-0.05)
        self.rewards.residual_torque_rate_l2 = RewTerm(func=mdp.residual_torque_rate_l2, weight=-0.1)
        self.rewards.torque_saturation_l2 = RewTerm(func=mdp.torque_saturation_l2, weight=-0.5)
        self.rewards.joint_tracking_error_l2 = RewTerm(func=mdp.joint_tracking_error_l2, weight=-0.05)
        self.disable_zero_weight_rewards()
