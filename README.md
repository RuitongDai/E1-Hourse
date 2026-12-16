# E1-Hourse · E1 Quadruped

本项目用 Isaac Lab 和 RSL-RL PPO 训练 26 关节 E1 四足机器人的速度跟踪策略。Flat 和 Rough 共用空载模型 `E1_Quadruped.xml`，保留基座以外的机体质量随机化，关闭额外负载和负载课程。当前模型初始高度为 0.663 m，历史训练 `e1_quadruped_flat/2026-12-09_14-38-04` 的初始高度为 0.676 m。独立的 Payload 任务用该次训练导出的策略做负载补偿实验，见第 6 节。

| 地形 | 任务 ID | 训练目录 | 默认迭代次数 |
| --- | --- | --- | --- |
| 平地 | `RobotLab-Isaac-Velocity-Flat-E1-Quadruped` | `logs/rsl_rl/e1_quadruped_flat/` | 10000 |
| 复杂地形 | `RobotLab-Isaac-Velocity-Rough-E1-Quadruped` | `logs/rsl_rl/e1_quadruped_rough/` | 20000 |
| 负载平地 | `RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload` | `logs/rsl_rl/e1_quadruped_payload_flat/` | 10000 |

## 1. 环境配置

以下命令适用于 Linux、NVIDIA GPU、Python 3.12 和 uv。锁文件使用 CUDA 13.0 版 PyTorch。先用 `nvidia-smi` 确认驱动能访问 GPU。图形回放还需要可用的桌面和 OpenGL。

```text
/home/dai/dog/
├── IsaacLab/     # v3.0.0
└── E1-Hourse/
```

本机已有同级 IsaacLab。换机器时，若缺少该目录，在两个项目的父目录执行以下命令。

```bash
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git IsaacLab
```

在新项目根目录创建独立的 `.venv`，安装 MJCF 导入器并确认任务注册。后续命令都在该目录执行。项目通过 `pyproject.toml` 引用同级 IsaacLab，不需要安装 robot_lab 或轮足项目。

```bash
cd /home/dai/dog/E1-Hourse
uv sync --locked --extra importers
uv run --locked --extra importers isaaclab list_envs --keyword E1-Quadruped
uv run --locked --extra importers pytest -q
```

机器人和网格随项目提供。场景用到的 Isaac Lab 地面、材质等资源需要可访问的资源服务或本地缓存。已有本地资源时可将 `ISAACSIM_ASSET_ROOT` 指向资源根目录。

## 2. 从头训练

**平地 Flat**

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --num_envs 4096 --max_iterations 10000 \
  --viz none physics=newton_mjwarp
```

**复杂地形 Rough**

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Rough-E1-Quadruped \
  --num_envs 4096 --max_iterations 20000 \
  --viz none physics=newton_mjwarp
```

显存有限时可降低 `--num_envs`。首次运行可以用 `--num_envs 16 --max_iterations 2` 检查流程。每次训练都会创建带时间戳的目录，保存 `run.json`、`params/` 和 `model_*.pt`。默认每 500 轮保存一次，正常结束时也会保存。短测试也会生成 checkpoint，使用 `latest` 前请确认最近一次训练就是需要的实验。

## 3. 续训 Resume

本机 Isaac Lab 3.0 的统一入口用 `train --checkpoint` 续训，无需额外的 `--resume`。以下命令从新项目当前任务的最近一次有效训练继续跑 2000 轮。

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint latest \
  --num_envs 4096 --max_iterations 2000 \
  --viz none physics=newton_mjwarp
```

**从原项目指定的平地模型续训**

历史日志仍在原项目。以下示例使用 12 月 9 日空载训练的 `model_9999.pt`，也可指定其他空载平地模型的绝对路径。

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint /home/dai/dog/robot_lab/logs/rsl_rl/e1_quadruped_flat/2026-12-09_14-38-04/model_9999.pt \
  --num_envs 4096 --max_iterations 2000 \
  --viz none physics=newton_mjwarp
```

续训默认加载网络、优化器和迭代计数，`--max_iterations` 表示本次追加的轮数。结果写入新的时间戳目录。若要从头复现空载训练，请使用第 2 节的命令。`latest` 按任务 ID 查找，无法区分同一任务下的空载与负载模型。

续训 Rough 时，把任务换成 `RobotLab-Isaac-Velocity-Rough-E1-Quadruped`，使用 `latest` 或指定 Rough 模型。两种地形的 Critic 观测有差异，请使用对应地形的 checkpoint。

## 4. 回放 Play

**最近的平地模型**

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint latest --num_envs 4 \
  --viz newton_gl physics=newton_mjwarp
```

**最近的复杂地形模型**

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Rough-E1-Quadruped \
  --checkpoint latest --num_envs 4 \
  --viz newton_gl physics=newton_mjwarp
```

**指定旧模型并给定 1 m/s 前进指令**

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint /home/dai/dog/robot_lab/logs/rsl_rl/e1_quadruped_flat/2026-12-09_14-38-04/model_9999.pt \
  --num_envs 1 --viz newton_gl physics=newton_mjwarp \
  env.commands.base_velocity.heading_command=False \
  env.commands.base_velocity.rel_standing_envs=0.0 \
  'env.commands.base_velocity.ranges.lin_vel_x=[1.0,1.0]' \
  'env.commands.base_velocity.ranges.lin_vel_y=[0.0,0.0]' \
  'env.commands.base_velocity.ranges.ang_vel_z=[0.0,0.0]'
```

无图形界面时将 `--viz newton_gl` 改成 `--viz none`，按 Ctrl+C 退出。回放会在所选 checkpoint 旁的 `exported/` 下导出策略。若想保留原训练目录不变，先将模型复制到新目录，再指定副本的路径。

## 5. 代码位置

- [机器人和关节配置](source/e1_hourse/assets/e1_quadruped.py) 定义模型路径、关节顺序、PD 参数和动作缩放。
- [基础环境](source/e1_hourse/tasks/locomotion/velocity_env_cfg.py) 定义观测、动作、事件、奖励和仿真步长。
- [Rough 配置](source/e1_hourse/tasks/locomotion/rough_env_cfg.py) 定义四足任务的奖励权重和随机化参数。[Flat 配置](source/e1_hourse/tasks/locomotion/flat_env_cfg.py) 继承该配置并切换到平地。
- [PPO 配置](source/e1_hourse/tasks/locomotion/agents/rsl_rl_ppo_cfg.py) 定义网络结构、学习率、迭代次数和保存频率。

## 6. P3 平地负载补偿

**启动训练**

在项目根目录运行。P1 已随项目提供，首次训练 P3 时省略 `--checkpoint`。

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --num_envs 4096 --max_iterations 10000 \
  --viz none physics=newton_mjwarp
```

首次检查可改用 `--num_envs 16 --max_iterations 2 --experiment_name p3_smoke`。没有 GPU 时可追加 `--device cpu agent.device=cpu env.sim.physics.use_cuda_graph=False`。启用 CPU 仿真集成测试可运行 `E1_NEWTON_TEST=1 .venv/bin/python -m pytest -q`，需要第 1 节的资源和导入器。

**探索与监控**

P3 的高斯探索标准差初始值为 0.3，采样时限制在 0.05～0.5，熵系数为 0.0001。每 500 轮保存一次检查点。旧检查点会恢复原来的网络和优化器参数，限制探索噪声无法直接修正已经饱和的网络输出。建议保留旧实验，从头训练新版 P3。

训练终端和 TensorBoard 每轮记录以下指标。饱和率按全部环境、控制步和关节统计，取值为 0～1。计算在负载和力矩缩放之前进行，电机力矩是否达到上限需要另行检查。

| 指标 | 含义 |
| --- | --- |
| `Policy/mean_std` | 各关节实际采样标准差的均值 |
| `Payload/action_saturation_rate` | 加入探索噪声后，动作经过 tanh 的绝对值超过 0.95 的比例 |
| `Payload/mean_saturation_rate` | 在同一批观测上，去掉采样噪声后超过相同阈值的比例 |
| `Payload/actor_mean` | 补偿 Actor 的原始输出均值，保留正负号 |
| `Payload/actor_abs_mean` | 补偿 Actor 的原始输出绝对值均值，避免正负抵消 |

**固定负载回放和对照**

将下方的 `latest` 换成指定 P3 检查点路径可锁定同一模型。示例固定为 20 kg。

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --checkpoint latest --num_envs 4 --viz newton_gl physics=newton_mjwarp \
  'env.events.randomize_rigid_body_mass_base.params.mass_distribution_params=[20.0,20.0]'
```

- 固定质量时两个端点相等，课程停止升档。改为 `[0.0,0.0]` 可检查空载补偿归零。
- 保持同一负载、种子和速度命令，追加 `env.actions.joint_pos.residual_torque_scale=0.0` 可测量仅靠 P1 的表现。比较速度误差、机身高度、关节跟踪误差、力矩饱和与提前终止情况。
- 续训时在训练命令中加 `--checkpoint` 和 P3 的 `model_*.pt` 路径。PPO 检查点不保存环境课程计数。按日志中的 `Curriculum/payload_levels` 手动恢复负载上限，例如追加 `'env.events.randomize_rigid_body_mass_base.params.mass_distribution_params=[0.0,40.0]'`。新窗口从零开始计数。

**模型和文件**

- [冻结策略](source/e1_hourse/tasks/locomotion/mdp/nominal_policy.py) 使用 [P1 导出文件](source/e1_hourse/assets/E1_Quadruped/policies/nominal/) 中的 `policy_9999.pt` 批量推理。它与指定的 `policy_9999.onnx` 和外部权重 `.onnx.data` 来自同一次导出。任务检查 TorchScript 文件的 SHA-256，测试逐层核对 ONNX 权重。
- [环境](source/e1_hourse/tasks/locomotion/payload_flat_env_cfg.py) 和 [机器人配置](source/e1_hourse/assets/e1_quadruped_payload.py) 仅用于 Payload。固定在基座上方 0.13 m 的 `payload_link` 模拟刚性配重。每回合重置时按绝对质量设置负载并缩放惯量。它没有模拟乘员主动移动。
- [观测](source/e1_hourse/tasks/locomotion/mdp/payload_observations.py) 按顺序拼接 P1 的 87 维观测、当前 26 维 P1 动作、上一帧 26 维补偿原始动作、1 维归一化质量。P1 观测中的历史动作只取 P1 自己的输出。Critic 在 90 维无噪声观测上增加质量、上一帧 P1 动作、机身高度、四足接触和归一化执行力矩，共 148 维。
- [PPO](source/e1_hourse/tasks/locomotion/agents/payload_ppo_cfg.py) 只更新补偿 Actor 和 Critic。**回放导出的 P3 模型仅包含 140 → 26 的补偿策略**，使用时还需要 P1 和下方的力矩计算。不能将其直接接入原来的 87 维位置策略接口。

**力矩和课程**

[动作模块](source/e1_hourse/tasks/locomotion/mdp/payload_actions.py) 每 20 ms 更新一次目标，沿用 P1 关节顺序、位置缩放和限位。显式 PD 每 5 ms 用当前关节状态计算力矩。以下计算按关节进行。

```text
q_target = clip_position(q_default + action_scale * a_P1)
delta_tau = clip(mass_kg / 80, 0, 1) * 0.5 * tau_limit * tanh(a_P3)
tau = clip(Kp * (q_target - q) - Kd * dq + delta_tau, -tau_limit, tau_limit)
```

仿真将零质量钳制到 1e-6 kg，动作模块将该值视作零。空载时补偿严格为零。原 Flat 使用隐式 PD，Payload 使用显式 PD，两者的瞬时力矩可能有差异。当前 Isaac Lab 版本提示显式执行器的这条执行路径已弃用，升级时应重新核对限幅和空载对照。

[奖励](source/e1_hourse/tasks/locomotion/mdp/payload_rewards.py) 增加 0.658 m 的高度目标、机身俯仰、补偿幅度与变化、关节位置误差，以及请求力矩超过上限 90% 的惩罚。

[负载课程](source/e1_hourse/tasks/locomotion/mdp/payload_curriculum.py) 默认从 0～20 kg 开始，每 10000 个控制步检查一次。初始分组为 0～2、2～10、10～20 kg，随后每 10 kg 增加一组。每组至少积累 64 个回合才评估。成功回合须完成至少 95% 时长、无提前失败，且线速度与角速度两项归一化平均跟踪得分均达到 0.75。连续两个评估窗口各组成功率均达到 90% 时，上限提高 10 kg，最高 80 kg。

**关闭补偿的基线**

在 CPU Newton MJWarp 上用种子 7 和两个并行环境做了 300 步直行测试。前进指令为 0.4 m/s，侧移与转向指令为零。关闭观测噪声、推力、增益、材质、其他机体质量和初始基座姿态随机化。均值排除前 25 步，提前重置的组不统计均值。

| 策略与负载 | 平均前进速度 | 平均机身高度 | 6 秒内的表现 |
| --- | --- | --- | --- |
| Flat 隐式 PD，空载 | 0.404 m/s | 0.6628 m | 无重置 |
| Payload 显式 PD，0 kg | 0.407 m/s | 0.6629 m | 无重置 |
| Payload 显式 PD，20 kg | 0.410 m/s | 0.6535 m | 无重置 |
| Payload 显式 PD，80 kg | — | — | 两个环境均在约 1.22 秒触发首次异常接触 |

这些数据仅描述冻结 P1 且补偿为零时的一次短测。80 kg 只表示仿真课程上限。短训和回放无法确定实机额定承载能力或载人安全性。
