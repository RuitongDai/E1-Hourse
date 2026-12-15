# E1-Hourse · E1 Quadruped

本项目用 Isaac Lab 和 RSL-RL PPO 训练 26 关节 E1 四足机器人的速度跟踪策略。Flat 和 Rough 都使用 `E1_Quadruped_payload.xml`，带负载随机化和负载课程。保留原任务 ID，方便沿用已有命令和模型。

| 地形 | 任务 ID | 训练目录 | 默认迭代次数 |
| --- | --- | --- | --- |
| 平地 | `RobotLab-Isaac-Velocity-Flat-E1-Quadruped` | `logs/rsl_rl/e1_quadruped_flat/` | 12000 |
| 复杂地形 | `RobotLab-Isaac-Velocity-Rough-E1-Quadruped` | `logs/rsl_rl/e1_quadruped_rough/` | 20000 |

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
  --num_envs 4096 --max_iterations 12000 \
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

历史日志仍在原项目。首次迁移后可直接使用已有模型的绝对路径。以下示例选用本机已有的 `model_10000.pt`，可替换为其他同一任务的模型。

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint /home/dai/dog/robot_lab/logs/rsl_rl/e1_quadruped_flat/2026-12-15_14-10-21/model_10000.pt \
  --num_envs 4096 --max_iterations 2000 \
  --viz none physics=newton_mjwarp
```

续训默认加载网络、优化器和迭代计数，`--max_iterations` 表示本次追加的轮数。结果写入新的时间戳目录。仿真状态和负载课程统计不会从 PPO checkpoint 恢复。初始负载范围为 0.1～10 kg，达到升级条件后上限每次增加 10 kg，最高 80 kg。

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
  --checkpoint /home/dai/dog/robot_lab/logs/rsl_rl/e1_quadruped_flat/2026-12-15_14-10-21/model_10000.pt \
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
- [Rough 配置](source/e1_hourse/tasks/locomotion/rough_env_cfg.py) 定义四足任务的奖励权重、随机化和负载课程参数。[Flat 配置](source/e1_hourse/tasks/locomotion/flat_env_cfg.py) 继承该配置并切换到平地。
- [负载课程](source/e1_hourse/tasks/locomotion/mdp/payload_curriculum.py) 统计不同负载下的速度跟踪表现并调整负载上限。
- [PPO 配置](source/e1_hourse/tasks/locomotion/agents/rsl_rl_ppo_cfg.py) 定义网络结构、学习率、迭代次数和保存频率。
