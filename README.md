# E1-Hourse · E1 Quadruped

项目用 Isaac Lab 和 RSL-RL PPO 训练 E1 四足机器人的 26 个关节。训练分为三个阶段，评估、导出和部署都沿用这三个阶段的模型。

| 阶段 | 学习内容 | 输入和输出 |
| --- | --- | --- |
| [P1 · Locomotion](#2-p1-locomotion) | 空载学习四拍 Walk，训练基础 Actor 和 Critic | 平地 Actor 89 → 26 个位置动作，Critic 输入 92 维 |
| [P2 · 残差策略](#6-p2-残差策略) | 冻结 P1，用仿真真实质量训练残差 Actor 和新的 Critic | Actor 142 → 26 个补偿动作，Critic 输入 150 维 |
| [P3 · 负载估计](#11-p3-负载估计) | 冻结两个 Actor，用带质量标签的仿真记录拟合静态回归和 GRU | 每帧 139 维特征，输出估计质量，供 P2 和前馈缩放使用 |

仓库已包含带时钟的 P1，可直接按第 6 节从头训练 P2。随后做固定质量对照、合并导出和 Sim2Sim，最后用选定的合并模型采集 P3 数据。旧版 87 维 P1 和 140 维残差检查点与本版输入不兼容。旧版 114 维合并包仍可用原配估计器部署。

[![E1 负载控制架构图，展示双 Actor 训练、质量估计、力矩控制与部署入口](docs/e1-architecture.png)](docs/e1-architecture.svg)

| 地形 | 任务 ID | 训练目录 | 默认迭代次数 |
| --- | --- | --- | --- |
| 平地 | `RobotLab-Isaac-Velocity-Flat-E1-Quadruped` | `logs/rsl_rl/e1_quadruped_flat/` | 10000 |
| 复杂地形 | `RobotLab-Isaac-Velocity-Rough-E1-Quadruped` | `logs/rsl_rl/e1_quadruped_rough/` | 20000 |
| 负载平地 | `RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload` | `logs/rsl_rl/e1_quadruped_payload_flat/` | 10000 |

[固定负载评估](#7-固定负载对照评估) · [合并导出](#8-双-actor-合并导出) · [Sim2Sim](#9-原生-mujoco-sim2sim) · [Sim2Real](#10-sim2real)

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

## 2. P1 Locomotion

Flat 和 Rough 共用空载模型 `E1_Quadruped.xml`，关闭额外负载和负载课程。下游 P2 使用 Flat。平地策略在原有 87 维观测末尾加入 [Gait Clock](source/e1_hourse/tasks/locomotion/mdp/gait_clock.py) 的正弦、余弦，Actor 和 Critic 共用相位。1.5 Hz 四拍 Walk 依次抬左前、右后、右前、左后，目标支撑占比 75%。周期接触奖励权重为 0.6，无转向时乘 0.3。脚的落点和运动幅度由 PPO 学习。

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

续训默认加载网络、优化器和迭代计数，`--max_iterations` 表示本次追加的轮数。结果写入新的时间戳目录。若要从头复现空载训练，请使用第 2 节的命令。`latest` 按任务 ID 查找，无法区分同一任务下新旧观测维度。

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

**指定带时钟的模型并给定 1 m/s 前进指令**

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint logs/rsl_rl/e1_quadruped_flat/2026-12-23_10-26-33/model_9999.pt \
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

## 6. P2 残差策略

**启动训练**

当前冻结的 P1 来自 `logs/rsl_rl/e1_quadruped_flat/2026-12-23_10-26-33/exported/policy_9999.pt`。同批的 TorchScript、ONNX 和外部权重已复制到 [policies/walk](source/e1_hourse/assets/E1_Quadruped/policies/walk/)，训练无需原日志。旧文件保留在 `policies/nominal/`。

首次运行省略 `--checkpoint`。若以后更换 P1，请同步替换 Walk 目录的三份导出文件，按 `sha256sum` 结果更新 [nominal_policy_sha256](source/e1_hourse/tasks/locomotion/mdp/payload_actions.py)，核对关节顺序、观测、时钟参数与动作缩放，并重新训练 P2 和采集 P3 数据。

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --num_envs 4096 --max_iterations 10000 \
  --viz none physics=newton_mjwarp
```

首次检查可改用 `--num_envs 16 --max_iterations 2 --experiment_name p2_smoke`。没有 GPU 时可追加 `--device cpu agent.device=cpu env.sim.physics.use_cuda_graph=False`。启用 CPU 仿真集成测试可运行 `E1_NEWTON_TEST=1 .venv/bin/python -m pytest -q`，需要第 1 节的资源和导入器。

**探索与监控**

P2 的高斯探索标准差初始值为 0.3，采样时限制在 0.05～0.5，熵系数为 0.0001。每 500 轮保存一次检查点。旧检查点会恢复原来的网络和优化器参数，限制探索噪声无法直接修正已经饱和的网络输出。建议保留旧实验，从头训练新版 P2。

训练终端和 TensorBoard 每轮记录以下指标。饱和率按全部环境、控制步和关节统计，取值为 0～1。计算在负载和力矩缩放之前进行，电机力矩是否达到上限需要另行检查。

| 指标 | 含义 |
| --- | --- |
| `Policy/mean_std` | 各关节实际采样标准差的均值 |
| `Payload/action_saturation_rate` | 加入探索噪声后，动作经过 tanh 的绝对值超过 0.95 的比例 |
| `Payload/mean_saturation_rate` | 在同一批观测上，去掉采样噪声后超过相同阈值的比例 |
| `Payload/actor_mean` | 补偿 Actor 的原始输出均值，保留正负号 |
| `Payload/actor_abs_mean` | 补偿 Actor 的原始输出绝对值均值，避免正负抵消 |

**固定负载回放和对照**

训练完成后把下面的时间戳换成新 P2 的目录名，选择同一次训练的轮数。在同一终端继续使用这些变量。示例给定 20 kg。

```bash
RUN=你的新P2训练时间戳
ITER=9999
P2_RUN="logs/rsl_rl/e1_quadruped_payload_flat/$RUN"
CKPT="$P2_RUN/model_$ITER.pt"
POLICY="outputs/policies/$RUN/model_$ITER"
EST="outputs/estimation/$RUN/model_$ITER"

uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --checkpoint "$CKPT" --num_envs 4 --viz newton_gl physics=newton_mjwarp \
  'env.events.randomize_rigid_body_mass_base.params.mass_distribution_params=[20.0,20.0]'
```

- 固定质量时两个端点相等，课程停止升档。改为 `[0.0,0.0]` 可检查空载补偿归零。
- 保持同一负载、种子和速度命令，追加 `env.actions.joint_pos.residual_torque_scale=0.0` 可测量仅靠 P1 的表现。比较速度误差、机身高度、关节跟踪误差、力矩饱和与提前终止情况。
- 续训时在训练命令中加 `--checkpoint` 和 P2 的 `model_*.pt` 路径。PPO 检查点不保存环境课程计数。按日志中的 `Curriculum/payload_levels` 手动恢复负载上限，例如追加 `'env.events.randomize_rigid_body_mass_base.params.mass_distribution_params=[0.0,40.0]'`。新窗口从零开始计数。

**模型和文件**

- [冻结策略](source/e1_hourse/tasks/locomotion/mdp/nominal_policy.py) 使用 [P1 导出文件](source/e1_hourse/assets/E1_Quadruped/policies/walk/) 中的 `policy_9999.pt` 批量推理。它与指定的 `policy_9999.onnx` 和外部权重 `.onnx.data` 来自同一次导出。任务检查 TorchScript 文件的 SHA-256，测试逐层核对 ONNX 权重。
- [环境](source/e1_hourse/tasks/locomotion/payload_flat_env_cfg.py) 和 [机器人配置](source/e1_hourse/assets/e1_quadruped_payload.py) 仅用于 Payload。固定在基座上方 0.13 m 的 `payload_link` 模拟刚性配重。每回合重置时按绝对质量设置负载并缩放惯量。它没有模拟乘员主动移动。
- [观测](source/e1_hourse/tasks/locomotion/mdp/payload_observations.py) 按顺序拼接 P1 的 89 维观测、当前 26 维 P1 动作、上一帧 26 维补偿原始动作、1 维归一化质量。P1 观测中的历史动作只取 P1 自己的输出。Critic 在 92 维无噪声观测上增加质量、上一帧 P1 动作、机身高度、四足接触和归一化执行力矩，共 150 维。
- [PPO](source/e1_hourse/tasks/locomotion/agents/payload_ppo_cfg.py) 只更新补偿 Actor 和 Critic。**回放导出的 P2 模型仅包含 142 → 26 的补偿策略**，使用时还需要 P1 和下方的力矩计算。要在一次推理中运行两个 Actor，请按[第 8 节](#8-双-actor-合并导出)合并导出。

**力矩和课程**

[动作模块](source/e1_hourse/tasks/locomotion/mdp/payload_actions.py) 每 20 ms 更新一次目标，沿用 P1 关节顺序、位置缩放和限位。显式 PD 每 5 ms 用当前关节状态计算力矩。以下计算按关节进行。

```text
q_target = clip_position(q_default + action_scale * a_P1)
delta_tau = clip(mass_kg / 80, 0, 1) * 0.5 * tau_limit * tanh(a_P2)
tau = clip(Kp * (q_target - q) - Kd * dq + delta_tau, -tau_limit, tau_limit)
```

仿真将零质量钳制到 1e-6 kg，动作模块将该值视作零。空载时补偿严格为零。原 Flat 使用隐式 PD，Payload 使用显式 PD，两者的瞬时力矩可能有差异。当前 Isaac Lab 版本提示显式执行器的这条执行路径已弃用，升级时应重新核对限幅和空载对照。

[奖励](source/e1_hourse/tasks/locomotion/mdp/payload_rewards.py) 增加 0.658 m 的高度目标、机身俯仰、补偿幅度与变化、关节位置误差，以及请求力矩超过上限 90% 的惩罚。

[负载课程](source/e1_hourse/tasks/locomotion/mdp/payload_curriculum.py) 默认从 0～20 kg 开始，每 10000 个控制步检查一次。初始分组为 0～2、2～10、10～20 kg，随后每 10 kg 增加一组。每组至少积累 64 个回合才评估。成功回合须完成至少 95% 时长、无提前失败，且线速度与角速度两项归一化平均跟踪得分均达到 0.75。连续两个评估窗口各组成功率均达到 90% 时，上限提高 10 kg，最高 80 kg。

**历史基线（旧版无时钟 P1，仅供对照）**

在 CPU Newton MJWarp 上用种子 7 和两个并行环境做了 300 步直行测试。前进指令为 0.4 m/s，侧移与转向指令为零。关闭观测噪声、推力、增益、材质、其他机体质量和初始基座姿态随机化。均值排除前 25 步，提前重置的组不统计均值。

| 策略与负载 | 平均前进速度 | 平均机身高度 | 6 秒内的表现 |
| --- | --- | --- | --- |
| Flat 隐式 PD，空载 | 0.404 m/s | 0.6628 m | 无重置 |
| Payload 显式 PD，0 kg | 0.407 m/s | 0.6629 m | 无重置 |
| Payload 显式 PD，20 kg | 0.410 m/s | 0.6535 m | 无重置 |
| Payload 显式 PD，80 kg | — | — | 两个环境均在约 1.22 秒触发首次异常接触 |

这些数据仅描述冻结 P1 且补偿为零时的一次短测。80 kg 只表示仿真课程上限。短训和回放无法确定实机额定承载能力或载人安全性。

## 7. 固定负载对照评估

[评估程序](scripts/evaluation/evaluate_payload.py) 读取 P2 训练检查点 `model_*.pt`，自动加载第 6 节的冻结 P1。两组都用同一个 Payload 环境、显式 PD、相同的速度指令和成对的初始状态。`nominal` 关闭补偿，`residual` 使用 P2 的确定性输出与 0.5 力矩缩放。评估不更新权重，也不向训练目录写入文件。

### 7.1 先跑小规模对照

在项目根目录运行。以下示例选取 0、40、80 kg，每个负载各测试两种模式、8 个环境，合计 48 个首回合。`--local-plane` 使用随工具提供的[水平碰撞平面](scripts/evaluation/plane.usda)，沿用任务地面物理材质，适合缺少在线资源时的离线预检。

```bash
uv run --locked --extra importers python scripts/evaluation/evaluate_payload.py \
  --checkpoint "$CKPT" --device cpu --local-plane \
  --payloads 0 40 80 --num_envs 8 --seeds 7 --duration 20 --vx 0.4 \
  --output "outputs/evaluation/$RUN/check_$ITER" --plot
```

先看 `summary.csv` 的 `completed`、`survival_rate` 和 `success_rate`。0 kg 时两组的 `residual_abs_nm` 均应为 0。若重载下存活率高而任务成功率低，先查看平面速度及偏航角速度误差，再检查关节限幅和机身姿态。

下表是旧版无时钟 `2026-12-16_09-44-29/model_8000` 在离线平面的 CPU 预检结果。指令为前进 0.4 m/s，每组 8 个首回合，仅使用种子 7。分子分别表示跑满 20 秒的回合数和同时通过速度跟踪门槛的回合数。

| 负载 | 补偿 | 跑满时长 | 任务成功 | 平面速度 RMSE（m/s） | 平均机身高度（m） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 kg | 关 / 开 | 各 8/8 | 各 8/8 | 0.0477 | 0.6630 |
| 40 kg | 关 | 8/8 | 0/8 | 0.2394 | 0.6351 |
| 40 kg | 开 | 8/8 | 8/8 | 0.0649 | 0.6629 |
| 80 kg | 关 | 0/8 | 0/8 | — | — |
| 80 kg | 开 | 8/8 | 8/8 | 0.0738 | 0.6644 |

80 kg 无补偿组平均在 1.38 s 终止。开启补偿后，四个踝俯仰关节都出现过请求力矩超限，左前踝最高，平均占该关节采样点的 0.40%。上述数据只适用于本次预检。

### 7.2 正式直行实验

正式实验默认加载 Isaac Lab 原始地面，需要第 1 节的资源。以下命令跑 9 个负载、2 种模式、5 个种子，每组 128 个并行环境，共 11520 个首回合。默认输出目录由训练时间戳和模型文件名确定。

```bash
uv run --locked --extra importers python scripts/evaluation/evaluate_payload.py \
  --checkpoint "$CKPT" --device cuda:0 \
  --payloads 0 10 20 30 40 50 60 70 80 --modes nominal residual \
  --num_envs 128 --seeds 1 2 3 4 5 --duration 20 --vx 0.4 --plot
```

每一组相同指令、负载和种子的对照全部完成后，工具将数据保存到输出目录的 `.batches/`。中断后在原命令末尾追加 `--resume`，程序会校验配置及模型哈希，复用完整组并重跑缺失组。重新实验时可指定新的 `--output`，默认拒绝写入非空目录。不要让两个进程同时写同一个目录。

### 7.3 多方向实验与绘图

`--suite` 依次测试站立、0.3 / 0.4 / 0.8 m/s 前进、0.4 m/s 后退、左右各 0.3 m/s 侧移、左右各 0.5 rad/s 转向。每条命令单独汇总和绘图。单独测试时用 `--vx`、`--vy`、`--yaw`，例如原地转向用 `--vx 0 --yaw 0.5`。任务会将不超过 0.2 m/s 的平移指令清零，评估程序会拒绝该范围内的非零指令。

```bash
uv run --locked --extra importers python scripts/evaluation/evaluate_payload.py \
  --checkpoint "$CKPT" \
  --suite --payloads 0 20 40 60 80 --num_envs 128 --seeds 1 2 3 4 5 \
  --output "outputs/evaluation/$RUN/motions_$ITER" --plot
```

已完成的实验可独立重绘，无需启动仿真。下面的路径对应第 7.2 节。

```bash
uv run --locked --extra importers python scripts/evaluation/plot_results.py \
  --results "outputs/evaluation/$RUN/model_$ITER"
```

### 7.4 统计口径与文件

- 关闭探索噪声、观测噪声、课程、随机推力、关节增益、接触材质和其他机体质量随机化。保留任务的初始机身位姿随机化。每组核对实际负载、指令和两种模式的初始状态。
- [采集器](scripts/evaluation/recorder.py) 从起步开始记录，包含终止帧，每个环境只统计第一次重置前的回合。关节位置、速度和力矩按 200 Hz 采集，机身状态和足端接触按 50 Hz 采集。时长必须是 0.02 s 的正整数倍。
- **存活率**统计完整运行指定时长且无异常终止或越界的回合。**任务成功率**还要求全程机身坐标系平面速度向量 RMSE 小于 0.1 m/s、偏航角速度 RMSE 小于 0.15 rad/s。可用 `--velocity-tol` 和 `--yaw-tol` 调整。两者都以全部试验为分母，CSV 比例值为 0～1。
- [指标计算](scripts/evaluation/metrics.py) 用 0.658 m 作为机身目标高度。关节利用率为执行力矩绝对值除以仿真上限，超限率统计限幅前请求力矩绝对值超过上限的比例。机械功率取各关节力矩与角速度乘积的绝对值之和。足滑指标使用接触时踝部连杆原点的平面速度作近似。
- 汇总中的姿态、跟踪、功率等指标按跑满时长的有效回合取均值。没有完整回合时留空。失败组仍保留存活时间和终止前的关节统计，比较不同组时需同时查看样本量。刚性配重仿真结果无法证明实机额定承重或载人安全性。

| 输出 | 内容 |
| --- | --- |
| `config.yaml` | 模型路径与 SHA-256、地面选项、步长、种子、速度指令、初始位姿范围和阈值 |
| `summary.csv` | 每个指令、负载和模式一行，跨种子汇总，平均存活时长包含失败回合 |
| `episodes.csv` | 每个种子与环境的首回合时长、存活和成功标记、速度、姿态、振动、足滑与关节指标 |
| `joint_metrics.csv` | 每组每个关节一行，包含失败前缀，各环境等权平均，峰值利用率取组内最大值 |
| `trajectories/*.npz` | 每组默认保存环境 0 的首回合。物理步时间轴 `physics_s` 对应 `q/dq/target/pd/residual/requested/applied`，控制步时间轴 `control_s` 对应机身位姿、速度、足端位置和接触状态 |
| `figures/` | [绘图程序](scripts/evaluation/plot_results.py) 生成存活与成功率、速度跟踪、高度、姿态、关节跟踪、补偿与功率、26 关节峰值利用率热力图，以及最大负载下第一个种子环境 0 的右前踝关节分析和力矩分解图 |

`--traces N` 控制每组保留的轨迹数。设为 0 可减少磁盘占用，此时只生成前 7 张统计图。完整评估目录位于 Git 忽略的 `outputs/` 下。

## 8. 双 Actor 合并导出

[导出工具](scripts/export/export_combined.py) 将冻结的 P1 和选定的 P2 封装为单个 FP32 ONNX，固定批量为 1。模型内嵌全部权重，不需要 `.onnx.data`。本节沿用第 6 节的 `CKPT` 与 `POLICY`。导出不启动仿真，也不修改训练目录或评估结果。

### 8.1 导出与验证

在项目根目录运行。保留训练目录中的 `params/env.yaml` 和 `params/agent.yaml`，工具从中读取训练时的关节顺序、控制参数、观测处理和网络结构。默认 P1 是项目内的 `policies/walk/policy_9999.pt`，可通过 `--nominal` 指向同一模型的副本，SHA-256 必须与训练记录一致。

```bash
.venv/bin/python scripts/export/export_combined.py \
  --checkpoint "$CKPT" --verify --benchmark --runtime-python .venv-deploy/bin/python
```

测时示例使用 [部署环境](deploy/README.md#新环境和回归测试)。尚未安装时可只保留 `--checkpoint "$CKPT" --verify`。默认输出为 `outputs/policies/<训练时间戳>/model_<轮数>/`。已有同名结果时，直接使用第 8.3 节复验，或在导出命令后追加 `--output outputs/policies/another_export` 指定新目录。全部请求的检查成功后才发布文件。

| 文件 | 用途 |
| --- | --- |
| `combined_policy_<轮数>.onnx` | 单文件双 Actor 推理，opset 18 |
| `policy_config.yaml` | 输入输出索引、尺度、裁剪、历史动作、关节参数、来源与文件哈希 |
| `combined_policy_<轮数>.pt` | 同一计算逻辑的 TorchScript 版本 |
| `verification.json` | `--verify` 生成的单帧与连续反馈误差、质量门控和验证后端 |
| `benchmark.json` | `--benchmark` 生成的单模型与双会话 CPU 延迟、文件大小、运行后端 |

仿真接入时使用 ONNX 和配套 YAML。仅加载第 6 节回放生成的 `policy_<轮数>.onnx` 会得到单独的 P2，输入输出维度不同。导出目录由 Git 忽略，迁移工作区时请另行复制。

### 8.2 模型接口

[组合网络](scripts/export/combined_policy.py) 接受已预处理的 `obs`，形状为 `[1, 116]`。以下切片均为左闭右开。按 YAML 中的 `joint_names` 排列所有关节向量，在模型外先裁剪再缩放，不要重复处理已缩放的观测。

| 输入切片 | 数值 |
| --- | --- |
| `0:3` | 机身坐标系角速度，rad/s，缩放 0.25 |
| `3:6` | 机身坐标系下的单位重力向量 |
| `6:9` | 前进、侧移、偏航角速度指令，单位为 m/s、m/s、rad/s |
| `9:35` | 相对默认位置的关节角，rad |
| `35:61` | 相对默认速度的关节角速度，rad/s，缩放 0.05 |
| `61:87` | 上一帧 P1 原始动作，按 P1 观测规则裁剪 |
| `87:89` | 当前步态相位的 sin、cos，静止时均为零 |
| `89:115` | 上一帧 P2 原始动作，保留 tanh 前的值 |
| `115:116` | 归一化质量。将 kg 除以 YAML 的 `max_mass` 后限制在 0～1，当前训练值为 80 kg，质量不超过 1e-6 kg 时置零 |

模型内部先用前 89 维计算 P1，再拼接 89 维观测、26 维当前 P1 动作、26 维历史 P2 动作和归一化质量，供 P2 使用。输出 `actions` 形状为 `[1, 52]`。

- `actions[:, :26]` 为 P1 原始动作，`actions[:, 26:]` 为 P2 原始动作。首次运行或重置时，两份历史清零。每个策略周期结束后用这两段原始输出更新历史。
- 模型外依照第 6 节计算位置目标及前馈力矩，参考 `postprocess()`。空载时归零的是补偿力矩。P2 原始输出仍可非零。
- 策略周期为 20 ms，仿真 PD 周期为 5 ms。外部控制器负责 PD、力矩相加和限幅。YAML 中的增益与力矩限值取自训练仿真，数据一致性测试不能替代闭环验证或实机能力验证。

[部署推理](deploy/common/policy.py) 读取 YAML 中的 `gait_clock`、`command_ranges` 和 `control.policy_dt`。进入运动时从第 0 步开始，按 `phase = (step × 0.02 × 1.5) % 1` 计算。平移指令模长大于 0.1 m/s 或偏航速度绝对值大于 0.1 rad/s 时输出 `[sin(2π phase), cos(2π phase)]`。判断使用实际送给策略的指令。停步时输出两个零，内部步数继续增加。状态机重置策略时清空时钟和两段历史。时钟只在模型外计算一次，两个 Actor 都看到同一相位。

### 8.3 单独复验和测时

[一致性验证](scripts/export/verify_combined.py) 会核对源模型和输出文件哈希、YAML 以及网络输出。在 0、20、40、60、80 kg 共比较 160 组单帧输入，并用 1000 帧合成传感器序列让各模型独立更新动作历史。默认误差判据为 `atol=1e-5`、`rtol=1e-4`。若发现同轮独立 P2 TorchScript，会先比对权重再用它作参考。移动过源模型时可追加 `--checkpoint` 和 `--nominal` 指向新路径。

```bash
.venv/bin/python scripts/export/verify_combined.py --directory "$POLICY"
```

[测时工具](scripts/export/benchmark.py) 先比较单会话和双会话的数值，再预热 100 次并交替计时 1000 次。双会话计入中间观测拼接，均不计加载、传感器采集或 PD 时间。验证和测时优先使用 ONNX Runtime。未安装时会用 `onnx.reference`，请查看报告中的 `backend`，参考解释器耗时不代表部署性能。导出时可追加 `--runtime-python /path/to/python`，单独指定已装 NumPy、ONNX Runtime 的测时解释器。

若第 6 节已回放并导出同轮残差 ONNX，可独立重测。

```bash
.venv-deploy/bin/python scripts/export/benchmark.py \
  --model "$POLICY/combined_policy_$ITER.onnx" \
  --nominal source/e1_hourse/assets/E1_Quadruped/policies/walk/policy_9999.onnx \
  --payload "$P2_RUN/exported/policy_$ITER.onnx"
```

## 9. 原生 MuJoCo Sim2Sim

使用独立部署环境和第 8 节合并模型。**请显式指定 `--policy "$POLICY"`，确认启动日志显示 `116 -> 52`。** 省略时仍指向历史 `model_8000`，以便复现旧实验。默认固定模式下，`--payload` 同时设置仿真刚性负载和策略输入，默认为 0 kg。未知负载模式见第 11 节。首次安装、手柄测试、状态切换和记录格式见 [deploy/README.md](deploy/README.md)。

```bash
# 桌面与手柄模式。按 X，等 STANDBY 后按 A，Y 进入阻尼，Back 重置，B 退出
.venv-deploy/bin/python -m deploy.sim2sim.main --policy "$POLICY" --payload 0

# 没有手柄时自动站立并直行。去掉 --headless 可打开 MuJoCo 窗口
.venv-deploy/bin/python -m deploy.sim2sim.main --policy "$POLICY" --headless --payload 40 --command 0.4 0 0 --duration 12
```

历史结果仅供对照。本机对旧版无时钟 `model_8000` 做了 0～80 kg、每 10 kg 一组的单次直行检查。每组 12 s，前 2 s 站立，接下来 2 s 策略渐入。9 组均跑满。80 kg 组后 8 s 的机身平均前向速度为 0.408 m/s，平均侧向速度为 0.050 m/s。末次采样时世界坐标横向偏移约 0.99 m，偏航约 20.85°。当前指令直接给偏航角速度，未启用航向保持。该检查用于验证部署流程，负载对照统计见第 7 节。

## 10. Sim2Real

[真机部署说明](deploy/README.md#sim2real) 包含安装、IMU 与关节映射核对、连续推理、手柄演练和控制模式边界。DroidUp SDK 已在 [deploy/sdk](deploy/sdk/) 独立打包，使用部署环境中的可编辑安装。真机与仿真共用合并模型、手柄和状态机，分别加载控制参数。

```bash
# 首次安装，在已创建 .venv-deploy 的仓库根目录执行
uv --no-config pip install --python .venv-deploy/bin/python -r deploy/requirements-real.txt pytest

# 离线检查，不访问机器人
.venv-deploy/bin/python -m deploy.sim2real.main --policy "$POLICY" --validate-policy-only
.venv-deploy/bin/python -m pytest -q deploy/tests/test_sim2real.py

# 确认硬件地址后读取一次反馈并推理，不发送电机命令
.venv-deploy/bin/python -m deploy.sim2real.main --policy "$POLICY" --read-only
```

默认只读。`--shadow` 可用实机反馈连续推理并保存 JSONL。只有明确选择 `--control` 才能发送命令。当前非零负载控制默认关闭，固件前馈行为和实际控制时序仍需验证。

## 11. P3 负载估计

P3 固定 P1 和 P2。估计器在模型外计算质量，替换合并观测最后一维的质量来源，同时决定前馈缩放。自动估计时，`--payload` 只设置仿真物理配重并提供评估真值。**估计器绑定合并 ONNX 的 SHA-256，新版还校验时钟参数**，换用 Walk 后须重新采集和拟合，不能只改哈希。

### 11.1 估计模式和特征

| `--estimator` | 站立阶段 | 运动阶段 |
| --- | --- | --- |
| `fixed` 默认 | 使用 `--payload`，可用 `--policy-mass` 单独指定策略质量 | 固定，用于已知质量或错配对照 |
| `static` 方案 A | 50 帧稳定站姿做回归 | 保持起步时的估计值 |
| `neural` 方案 B | 在 50 帧稳定站姿的最后 25 帧运行 GRU | 每步使用最近 25 帧更新 |
| `hybrid` | 方案 A 初始化 | 方案 B 修正，限制在初值上下 10 kg 内 |

[特征](deploy/common/estimation/features.py) 每帧 139 维，按策略关节顺序拼接角速度、投影重力、限速后指令、关节位置和速度、上一步目标角、当前角减上一步目标角、上一步前馈。目标角和前馈都取渐入后的值。真实质量和人为设置的策略质量单独保存在数据文件中。GRU 输入为 `[1,25,139]`，包含 0.5 s 的历史。ONNX 内含标准化和归一化质量输出。

### 11.2 从数据到部署模型

[采集脚本](scripts/estimation/collect_data.py) 使用 MuJoCo 和 ONNX Runtime。[拟合与神经网络训练](source/e1_hourse/payload_estimation/) 使用训练环境。沿用第 6 节的 `POLICY` 和 `EST`，每个模型单独保存结果。命令要求新的输出目录。用同一批动态回合的站立段拟合静态回归，用完整序列训练 GRU。

```bash
SIM=.venv-deploy/bin/python
PY=.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

$SIM -m scripts.estimation.collect_data --policy "$POLICY" --episodes 360 --duration 5 \
  --output "$EST/data"
$PY -m scripts.estimation.fit_static --dataset "$EST/data" --output "$EST/static"
$PY -m scripts.estimation.train_estimator --dataset "$EST/data" --epochs 30 --output "$EST/gru"
$PY -m scripts.estimation.export_estimator --checkpoint "$EST/gru/best.pt" --output "$EST/neural"

# 复制滤波和站立参数，改用当前目录下的 static/ 与 neural/
sed 's#../../outputs/estimation/##g' deploy/configs/estimation.yaml > "$EST/estimation.yaml"

$SIM -m deploy.sim2sim.main --policy "$POLICY" --headless --payload 60 \
  --estimator hybrid --estimation-config "$EST/estimation.yaml" --command 0.4 0 0 --duration 13
```

- 每 10 个回合按 8/1/1 划分训练、验证、测试。先站立 80 帧，丢弃前 30 帧，再执行最多 5 s 随机指令。采集随机化刚度、摩擦、阻尼、关节偏置和传感器噪声，允许策略输入与真实质量不同。
- 静态模型按验证集 MAE 在四膝平均误差、关节误差岭回归、多信号岭回归中选择。GRU 保存最佳权重和末轮权重。导出使用部署解释器对比 32 组 PyTorch 和 ONNX Runtime 输出。
- 可在训练命令加 `--no-ff` 并更换输出目录做消融，重新导出后将配置副本中的 `neural` 指向新文件。手柄和影子模式见[部署说明](deploy/README.md#p3-负载估计)。

### 11.3 质量敏感性与闭环对照

```bash
$SIM -m scripts.estimation.evaluate_sensitivity --policy "$POLICY" --output "$EST/sensitivity"
$SIM -m scripts.estimation.evaluate_closed_loop --policy "$POLICY" \
  --estimation-config "$EST/estimation.yaml" --output "$EST/closed_loop"
$SIM -m scripts.estimation.evaluate_closed_loop --policy "$POLICY" \
  --estimation-config "$EST/estimation.yaml" --seeds 0 13 24 --command 0 0 0.5 --output "$EST/turn"
$PY -m scripts.estimation.plot_results "$EST"/{sensitivity,closed_loop,turn}
```

默认物理配重为 0～80 kg，每 10 kg 一档。每次先站立 2 s、待机 1.4 s，再执行 10 s 的 0.4 m/s 直行，包含指令限速和动作渐入。种子 0 使用标称参数，正数种子按相同随机数给各方法施加关节零偏和刚度变化。可用 `--payloads 0 40 80` 缩小实验。敏感性脚本支持 `--errors -10 -5 0 5 10`，跳过超出 0～80 kg 的输入。

各目录下的 `results.csv` 保留每次试验的状态、质量误差、机身速度跟踪、姿态角速度、机身高度和世界坐标位移。机身高度降到 0.40 m 或直立方向投影降到 0.5 时标记跌倒。绘图脚本生成 `comparison.png` 和 `summary.json`，均值只统计跑满的回合。

**旧版无时钟模型的历史结果**。原静态回归测试 MAE 为 2.23 kg，GRU 运动窗口为 1.20 kg，屏蔽前馈后为 3.37 kg。下表为旧版各组回合的平均质量绝对误差，完成数包括真实质量对照 `oracle`。

| 场景 | 静态 A | GRU B | 混合 | 完成数 |
| --- | ---: | ---: | ---: | ---: |
| 标称直行 | 0.31 kg | 0.49 kg | 0.45 kg | 36/36 |
| 直行，种子 1、2、3 | 0.58 kg | 0.55 kg | 0.54 kg | 108/108 |
| 直行，刚度约 +4.7% 和 −4.2%，种子 13、24 | 2.59 kg | 0.86 kg | 0.85 kg | 72/72 |
| 原地转向 0.5 rad/s，种子 0、13、24 | 1.83 kg | 2.28 kg | 2.12 kg | 108/108 |

独立的 9×9 固定输入错配实验跑满 67/81 组，14 组跌倒均出现在低估至少 40 kg 的组合。这个观察只适用于本次工况。标称直行中，60 kg 的真实质量对照在 10 s 后也有约 1.03 m 横向偏移。估重准确度、直线运动质量和实际承载能力需要分别验证。所有数据来自固定刚性配重的仿真，尚未验证真人运动或真机估重。
