import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat


def base_pitch_l2(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]

    gravity_b = asset.data.projected_gravity_b.torch

    return torch.square(gravity_b[:, 0])


def feet_lateral_range_l2(
    env,
    asset_cfg: SceneEntityCfg,
    min_width: float = 0.20,
    max_width: float = 0.45,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    foot_pos_w = asset.data.body_link_pos_w.torch[
        :, asset_cfg.body_ids, :
    ]
    relative_pos = (
        foot_pos_w
        - asset.data.root_link_pos_w.torch[:, None, :]
    )
    quat = yaw_quat(
        asset.data.root_link_quat_w.torch
    )
    foot_pos_b = quat_apply_inverse(
        quat[:, None, :].expand(-1, 4, -1),
        relative_pos,
    )
    # Physical order: FL, FR, RL, RR
    front_width = foot_pos_b[:, 0, 1] - foot_pos_b[:, 1, 1]
    rear_width = foot_pos_b[:, 2, 1] - foot_pos_b[:, 3, 1]
    widths = torch.stack(
        [front_width, rear_width], dim=1
    )
    lower_error = torch.clamp(
        min_width - widths, min=0.0
    )
    upper_error = torch.clamp(
        widths - max_width, min=0.0
    )
    return torch.sum(
        lower_error.square() + upper_error.square(),
        dim=1,
    )


def residual_torque_l2(env):
    term = env.action_manager.get_term("joint_pos")
    return (term.residual_torque / term.torque_limits).square().sum(dim=-1)


def residual_torque_rate_l2(env):
    term = env.action_manager.get_term("joint_pos")
    change = term.residual_torque - term.previous_residual_torque
    return (change / term.torque_limits).square().sum(dim=-1)


def torque_saturation_l2(env, threshold: float = 0.9):
    term = env.action_manager.get_term("joint_pos")
    ratio = term.requested_torque.abs() / term.torque_limits
    return (ratio - threshold).clamp_min(0).square().sum(dim=-1)


def joint_tracking_error_l2(env):
    return env.action_manager.get_term("joint_pos").position_error.square().sum(dim=-1)
