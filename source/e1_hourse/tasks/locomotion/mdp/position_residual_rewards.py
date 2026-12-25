"""Regularizers for the position-residual payload task."""

import torch


def residual_position_l2(env):
    term = env.action_manager.get_term("joint_pos")
    scale = float(term.cfg.residual_position_scale)
    return (term.residual_position / scale).square().sum(dim=-1)


def residual_position_rate_l2(env):
    term = env.action_manager.get_term("joint_pos")
    scale = float(term.cfg.residual_position_scale)
    change = term.residual_position - term.previous_residual_position
    return (change / scale).square().sum(dim=-1)
