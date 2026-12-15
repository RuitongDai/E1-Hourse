# Copyright (c) 2024-2026 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from isaaclab.utils import configclass, replace
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg

from .mdp.payload_rewards import feet_lateral_range_l2
from .mdp.payload_rewards import base_pitch_l2
from .mdp.payload_curriculum import PayloadCurriculum

from .velocity_env_cfg import LocomotionVelocityRoughEnvCfg

##
# Pre-defined configs
##
from e1_hourse.assets.e1_quadruped import (
      E1_QUADRUPED_ACTION_SCALE,
      E1_QUADRUPED_CFG,
      E1_QUADRUPED_JOINT_NAMES,
  )


@configclass
class E1QuadrupedRoughEnvCfg(LocomotionVelocityRoughEnvCfg):
    base_link_name = "quadruped_base"
    foot_link_name = r"(?:front|rear)_(?:left|right)_ankle_roll_link"
    joint_names = list(E1_QUADRUPED_JOINT_NAMES)


    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # ------------------------------Scene------------------------------
        self.scene.robot = replace(E1_QUADRUPED_CFG, prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/quadruped_base"
        self.scene.height_scanner.spawn = None
        self.scene.height_scanner_base.prim_path = "{ENV_REGEX_NS}/Robot/Geometry/quadruped_base"
        self.scene.height_scanner_base.spawn = None

        # ------------------------------Observations------------------------------
        self.observations.policy.base_ang_vel.scale = 0.25
        self.observations.policy.joint_pos.scale = 1.0
        self.observations.policy.joint_vel.scale = 0.05
        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None
        self.observations.policy.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.policy.joint_vel.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_pos.params["asset_cfg"].joint_names = self.joint_names
        self.observations.critic.joint_vel.params["asset_cfg"].joint_names = self.joint_names

        # ------------------------------Actions------------------------------
        # reduce action scale
        self.actions.joint_pos.scale = E1_QUADRUPED_ACTION_SCALE.copy()
        self.actions.joint_pos.clip = {".*": (-100.0, 100.0)}
        self.actions.joint_pos.joint_names = self.joint_names

        # ------------------------------Events------------------------------
        self.events.randomize_reset_base.params = {
            "pose_range": {
                "x": (-0.1, 0.1),
                "y": (-0.1, 0.1),
                "z": (0.0, 0.0),
                "roll": (-0.05, 0.05),
                "pitch": (-0.05, 0.05),
                "yaw": (-0.1, 0.1),
            },
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        }
        # Payload mass randomization
        self.events.randomize_rigid_body_mass_base.params[
            "asset_cfg"
        ].body_names = ["payload_link"]
        self.events.randomize_rigid_body_mass_base.params[
            "mass_distribution_params"
        ] = (0.1 / 60.0, 10.0 / 60.0)
        self.events.randomize_rigid_body_mass_base.params[
            "operation"
        ] = "scale"
        self.events.randomize_rigid_body_mass_base.params[
            "recompute_inertia"
        ] = True
        self.events.randomize_rigid_body_mass_base.mode = "reset"

        # self.events.randomize_rigid_body_mass_base.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_rigid_body_mass_others.params[
            "asset_cfg"
        ].body_names = [
            r"^(?!(quadruped_base|payload_link)$).*"
        ]
        self.events.randomize_com_positions = None
        # self.events.randomize_com_positions.params["asset_cfg"].body_names = [self.base_link_name]
        self.events.randomize_apply_external_force_torque = None
        # self.events.randomize_apply_external_force_torque.params["asset_cfg"].body_names = [self.base_link_name]
        # self.events.randomize_apply_external_force_torque.params["force_range"] = (-30.0, 30.0)
        # self.events.randomize_apply_external_force_torque.params["torque_range"] = (-10.0, 10.0)

        # ------------------------------Rewards------------------------------
        # General
        self.rewards.is_terminated.weight = 0

        # Root penalties
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.1
        self.rewards.flat_orientation_l2.weight = -2.0
        self.rewards.base_pitch_l2 = RewTerm(
            func=base_pitch_l2,
            weight=-3.0,
        )
        self.rewards.base_height_l2.weight = -20.0
        self.rewards.base_height_l2.params["target_height"] = 0.658
        self.rewards.base_height_l2.params["asset_cfg"].body_names = [self.base_link_name]
        self.rewards.body_lin_acc_l2.weight = 0
        self.rewards.body_lin_acc_l2.params["asset_cfg"].body_names = [self.base_link_name]

        # Joint penalties
        self.rewards.joint_torques_l2.weight = -1e-5
        self.rewards.joint_vel_l2.weight = 0
        self.rewards.joint_acc_l2.weight = -1e-7
        # self.rewards.create_joint_deviation_l1_rewterm("joint_deviation_hip_l1", -0.2, [".*_hip_joint"])
        self.rewards.joint_pos_limits.weight = -5.0
        self.rewards.joint_vel_limits.weight = 0
        self.rewards.joint_power.weight = -1e-5
        self.rewards.stand_still.weight = -2.0
        self.rewards.joint_pos_penalty.weight = -0.30
        self.rewards.joint_mirror.weight = 0.0
        self.rewards.joint_mirror.params["mirror_joints"] = [
            ["FR_(hip|thigh|calf).*", "RL_(hip|thigh|calf).*"],
            ["FL_(hip|thigh|calf).*", "RR_(hip|thigh|calf).*"],
        ]
        self.rewards.create_joint_deviation_l1_rewterm(
            "joint_deviation_torso",
            -0.5,
            [r"(?:front|rear)_waist_yaw_joint"],
        )

        self.rewards.create_joint_deviation_l1_rewterm(
            "joint_deviation_hip_yaw",
            -0.2,
            [r"(?:front|rear)_(?:left|right)_hip_yaw_joint"],
        )

        self.rewards.create_joint_deviation_l1_rewterm(
            "joint_deviation_ankle_roll",
            -0.2,
            [r"(?:front|rear)_(?:left|right)_ankle_roll_joint"],
        )

        # Action penalties
        self.rewards.action_rate_l2.weight = -0.01

        # Contact sensor
        self.rewards.undesired_contacts.weight = -1.0
        self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [f"^(?!.*{self.foot_link_name}).*"]
        self.rewards.contact_forces.weight = 0
        self.rewards.contact_forces.params["sensor_cfg"].body_names = [self.foot_link_name]

        # Velocity-tracking rewards
        self.rewards.track_lin_vel_xy_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.weight = 1.5

        # Others
        self.rewards.feet_air_time.weight = 0.5
        self.rewards.feet_air_time.params["threshold"] = 0.15
        self.rewards.feet_air_time.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact.weight = 0
        self.rewards.feet_contact.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_contact_without_cmd.weight = 0.1
        self.rewards.feet_contact_without_cmd.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_stumble.weight = 0
        self.rewards.feet_stumble.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.weight = -0.15
        self.rewards.feet_slide.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_slide.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height.weight = 0
        self.rewards.feet_height.params["target_height"] = 0.05
        self.rewards.feet_height.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_height_body.weight = -0.0
        self.rewards.feet_height_body.params["target_height"] = -0.4
        self.rewards.feet_height_body.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_gait.weight = 0
        self.rewards.feet_gait.params["synced_feet_pair_names"] = (("FL_ankle_roll_link", "RR_ankle_roll_link"),
                                                                     ("FR_ankle_roll_link", "RL_ankle_roll_link"),)
        self.rewards.upward.weight = 0.0
        # 鼓励至少三足支撑
        self.rewards.feet_support.weight = -0.5
        self.rewards.feet_support.params[
            "sensor_cfg"
        ].body_names = [self.foot_link_name]
        self.rewards.feet_lateral_range_l2 = RewTerm(
            func=feet_lateral_range_l2,
            weight=-20.0,
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=[
                        "front_right_ankle_roll_link",
                        "front_left_ankle_roll_link",
                        "rear_left_ankle_roll_link",
                        "rear_right_ankle_roll_link",
                    ],
                    preserve_order=True,
                ),
                "min_width": 0.20,
                "max_width": 0.45,
            },
        )

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "E1QuadrupedRoughEnvCfg":
            self.disable_zero_weight_rewards()

        # ------------------------------Terminations------------------------------
        self.terminations.illegal_contact.params[
            "sensor_cfg"
        ].body_names = [
            "front_torso_link",
            "rear_torso_link",
            "front_pelvis",
            "rear_pelvis",
        ]

        self.terminations.illegal_contact.params[
            "threshold"
        ] = 1.0
        # self.terminations.illegal_contact = None

        # ------------------------------Curriculums------------------------------
        # self.curriculum.command_levels_lin_vel.params["range_multiplier"] = (0.2, 1.0)
        # self.curriculum.command_levels_ang_vel.params["range_multiplier"] = (0.2, 1.0)
        self.curriculum.command_levels_lin_vel = None
        self.curriculum.command_levels_ang_vel = None
        self.curriculum.payload_levels = CurrTerm(
            func=PayloadCurriculum,
            params={
                "nominal_mass": 60.0,
                "min_payload": 0.1,
                "initial_max_payload": 10.0,
                "target_max_payload": 80.0,
                "payload_increment": 10.0,

                "tracking_threshold": 0.75,
                "success_threshold": 0.9,

                "min_episodes": 64,
                "check_interval": 10000,
                "required_passes": 2,
            },
        )

        # ------------------------------Commands------------------------------
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
