import math
import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor


# 一个完整步态周期的频率
GAIT_FREQUENCY = 1.5
# 支撑相占比
DUTY_FACTOR = 0.75
# 四足摆动相起始位置
PHASE_OFFSETS = (0.0, 0.5, 0.75, 0.25)
# 运动指令判断阈值
LIN_VEL_THRESHOLD = 0.1
ANG_VEL_THRESHOLD = 0.1

# Persist these in the observation term so exports use the training run's clock.
CLOCK_PARAMS = dict(frequency=GAIT_FREQUENCY, linear_threshold=LIN_VEL_THRESHOLD,
                    angular_threshold=ANG_VEL_THRESHOLD)


def get_gait_phase(
    env: ManagerBasedRLEnv, frequency: float = GAIT_FREQUENCY,
) -> torch.Tensor:
    phase = (
        env.episode_length_buf.float()
        * env.step_dt
        * frequency
    ) % 1.0
    return phase

def is_moving(
    env: ManagerBasedRLEnv,
    command_name: str,
    linear_threshold: float = LIN_VEL_THRESHOLD,
    angular_threshold: float = ANG_VEL_THRESHOLD,
) -> torch.Tensor:
    command = env.command_manager.get_command(
        command_name
    )
    lin_vel = torch.linalg.norm(
        command[:, :2],
        dim=1,
    )
    ang_vel = torch.abs(command[:, 2])
    moving = (
        (lin_vel > linear_threshold)
        | (ang_vel > angular_threshold)
    )

    return moving

def gait_clock(
    env: ManagerBasedRLEnv,
    command_name: str,
    linear_threshold: float = LIN_VEL_THRESHOLD,
    angular_threshold: float = ANG_VEL_THRESHOLD,
    frequency: float = GAIT_FREQUENCY,
) -> torch.Tensor:
    phase = get_gait_phase(env, frequency)
    moving = is_moving(env, command_name, linear_threshold, angular_threshold)
    sin_phase = torch.sin(
        2 * math.pi * phase
    )
    cos_phase = torch.cos(
        2 * math.pi * phase
    )
    clock = torch.stack(
        [sin_phase, cos_phase],
        dim=-1,
    )
    clock = clock * moving.unsqueeze(-1).float()
    return clock

def get_foot_phase(
    env: ManagerBasedRLEnv,
) -> torch.Tensor:
    phase = get_gait_phase(env)
    foot_phase = torch.stack(
        [
            (phase - offset) % 1.0
            for offset in PHASE_OFFSETS
        ],
        dim=-1,
    )
    return foot_phase

def periodic_gait_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    straight_scale: float = 0.3,
) -> torch.Tensor:
    # 1. 获取速度命令
    command = env.command_manager.get_command(
        command_name
    )
    moving = is_moving(env, command_name)
    turning = (
        torch.abs(command[:, 2])
        > ANG_VEL_THRESHOLD
    )
    # 2. 获取四足步态相位
    foot_phase = get_foot_phase(env)
    swing_duration = 1.0 - DUTY_FACTOR
    # 3. 期望摆动状态和支撑状态
    desired_swing = foot_phase < swing_duration
    desired_stance = ~desired_swing
    # 4. 实际接触状态
    contact_sensor: ContactSensor = (
        env.scene.sensors[sensor_cfg.name]
    )
    contact = (
        contact_sensor.data.current_contact_time.torch[
            :, sensor_cfg.body_ids
        ] > 0.0
    )
    # 5. 摆动足奖励
    swing_reward = (
        desired_swing & ~contact
    ).float().sum(dim=1)
    swing_reward /= (
        desired_swing.float()
        .sum(dim=1)
        .clamp(min=1.0)
    )
    # 6. 支撑足奖励
    stance_reward = (
        desired_stance & contact
    ).float().sum(dim=1)
    stance_reward /= (
        desired_stance.float()
        .sum(dim=1)
        .clamp(min=1.0)
    )
    # 7. 综合奖励
    reward = (
        0.65 * swing_reward
        + 0.35 * stance_reward
    )
    # 8. 至少两条期望支撑腿实际接触
    support_num = (
        desired_stance & contact
    ).sum(dim=1)
    reward *= (support_num >= 2).float()
    # 9. 平滑相位切换
    swing_progress = torch.clamp(
        foot_phase / swing_duration,
        0.0,
        1.0,
    )
    transition_weight = (
        4.0
        * swing_progress
        * (1.0 - swing_progress)
    )
    transition_weight = (
        transition_weight
        * desired_swing.float()
    ).sum(dim=1)
    transition_weight = torch.clamp(
        transition_weight * 2.0,
        0.0,
        1.0,
    )
    reward *= transition_weight
    # 10. 转身时加强步态约束
    command_scale = torch.where(
        turning,
        torch.ones_like(reward),
        torch.full_like(reward, straight_scale),
    )
    reward *= command_scale
    # 11. 静止时关闭奖励
    reward *= moving.float()
    return reward
