# E1-Hourse

E1 四足机器马负载运动项目。项目使用 Isaac Lab 和 RSL-RL PPO 训练基础步态与负载残差策略，使用 MuJoCo 完成 Sim2Sim，使用独立 DroidUp SDK 完成 Sim2Real。

![E1 负载控制架构](docs/e1-architecture.png)

## 项目流程

| 阶段 | 作用 | 主要输出 |
| --- | --- | --- |
| P1 Locomotion | 学习空载四拍 Walk 和全方向运动 | 冻结的 nominal Actor |
| P2 Torque Residual | 冻结 P1，学习负载力矩残差 | 负载力矩残差 Actor |
| P2 Position Residual | 冻结 P1，学习负载位置残差 | 负载位置残差 Actor |
| P3 Payload Estimation | 从历史反馈和控制量估计负载质量 | GRU 估计器 |
| Deploy | 合并推理并运行 Sim2Sim 或 Sim2Real | 目标位置和可选前馈力矩 |

P1 和 P2 合并后使用 116 → 52 的接口。前 26 维是 P1 原始动作，后 26 维是 P2 原始动作。导出包中的 `policy_config.yaml` 保存 `residual_type`，部署端会自动识别位置残差或力矩残差。

位置残差模式发送最终目标关节位置，前馈力矩为零。力矩残差模式发送 P1 目标位置和 P2 前馈力矩。

项目说明见 [算法与代码](docs/algorithm.md) 和 [评估记录](docs/evaluation.md)。部署代码位于 `deploy/`，部署说明统一维护在本文件中。

## 1. 目录结构

```text
source/e1_hourse/                 Isaac Lab 任务、资产和冻结 P1
scripts/p1_sim2sim.py             P1 独立手柄仿真
scripts/evaluation/               P2 固定负载评估
scripts/export/                   P1 + P2 合并导出和验证
scripts/estimation/               P3 数据采集、GRU 训练和导出
deploy/common/                    观测、推理、手柄、状态机和估计器
deploy/sim2sim/                   MuJoCo 部署
deploy/sim2real/                  DroidUp 实机部署
deploy/configs/                   机器人、控制和估计器配置
deploy/sdk/                       独立 DroidUp SDK
outputs/policies/                 力矩残差导出包
outputs/policies_position/        位置残差导出包
outputs/estimation/               GRU 数据、模型和部署配置
```

## 2. 环境配置

以下命令适用于 Linux / Bash。完整训练与导出流程需要两个环境。已有导出包、只做部署时，可以跳过 Isaac Lab 和第 2.3 节。

| 环境 | Python | 用途 |
| --- | --- | --- |
| `.venv` | 3.12 | P1 / P2 训练、Play、评估、P3 数据采集与 GRU 训练、模型导出 |
| `.venv-deploy` | 3.13 | ONNX Runtime 导出校验、P1 独立仿真、Sim2Sim、Sim2Real |

### 2.1 准备 Git 和 uv

已安装 Git 和 uv 的机器可以跳过安装。Ubuntu 上可执行以下命令。

```bash
sudo apt update
sudo apt install -y git curl
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
git --version
uv --version
```

### 2.2 克隆 Isaac Lab 和 E1-Hourse

训练使用 **Isaac Lab v3.0.0**。在任意工作目录下依次克隆两个仓库，保持 `IsaacLab` 和 `E1-Hourse` 同级，以便 [pyproject.toml](pyproject.toml) 通过 `../IsaacLab` 引用源码。已有仓库时跳过对应的 `git clone`。

```bash
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git
git clone https://github.com/RuitongDai/E1-Hourse.git
cd E1-Hourse
```

```text
./
├── IsaacLab/
│   ├── pyproject.toml
│   └── source/isaaclab_newton/
└── E1-Hourse/
    ├── pyproject.toml
    ├── uv.lock
    ├── source/
    └── deploy/
```

**后续所有命令都在 `E1-Hourse` 项目根目录执行。**

### 2.3 训练环境 · Python 3.12

P1 / P2 默认使用 NVIDIA GPU 和 Newton MJWarp，项目锁定的 PyTorch 使用 CUDA 13.0 构建。先用 `nvidia-smi` 确认系统能识别显卡。下面的 `uv sync` 会创建 `.venv`，按 [uv.lock](uv.lock) 安装训练依赖并关联同级 Isaac Lab 源码，无需在 IsaacLab 目录另外创建环境。

```bash
git -C ../IsaacLab describe --tags --exact-match
nvidia-smi
uv python install 3.12
uv sync --python 3.12 --locked --extra importers
```

检查任务注册和 GPU 可用性。第一条命令应列出 E1 的 Flat、Rough 和两个 Payload 任务，第二条应显示 `CUDA available: True`。

```bash
.venv/bin/python -c 'import isaaclab, isaaclab_newton, rsl_rl, e1_hourse.tasks.locomotion, gymnasium as gym; print(*[k for k in gym.registry if "E1-Quadruped" in k], sep="\n")'
.venv/bin/python -c 'import torch; print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "CUDA available:", torch.cuda.is_available())'
```

第 3、4 节的 `uv run --locked --extra importers isaaclab ...` 自动使用 `.venv`。第 6 节直接使用 `python` 的 P3 命令需要先执行 `source .venv/bin/activate`。采集数据时请保留合并导出包中的 TorchScript 文件，训练环境缺少 ONNX Runtime 时会自动使用它。

> **P1 导出文件名**　原版 v3.0.0 的 RSL-RL Play 默认导出 `exported/policy.pt` 和 `exported/policy.onnx`。本文带迭代号的 `policy_9999.*` 来自本地命名修改。使用原版时，第 3.4 节请用 `--policy` 显式指定实际的 `policy.onnx`，并保留同目录的外部权重文件。再次 Play 同一实验前，先备份需要保留的导出文件。

### 2.4 部署环境 · Python 3.13

首次创建部署环境时运行以下命令。已有 `.venv-deploy` 时可跳过创建步骤，直接安装依赖。[requirements-real.txt](deploy/requirements-real.txt) 同时安装 MuJoCo、ONNX Runtime、手柄依赖和仓库内的 [DroidUp SDK](deploy/sdk)，无需另行克隆 SDK。

```bash
uv python install 3.13
uv venv --no-project --python 3.13 .venv-deploy
uv --no-config pip install --python .venv-deploy/bin/python \
  -r deploy/requirements-real.txt pytest
```

全新克隆后可先做离线检查，无需训练日志、导出包、手柄或机器人。

```bash
.venv-deploy/bin/python -c 'import droidup, mujoco, onnxruntime, pygame; print("MuJoCo", mujoco.__version__, "ONNX Runtime", onnxruntime.__version__)'
.venv-deploy/bin/python -m pytest -q deploy/tests/test_walk.py
```

准备好测试所用的策略和估计器后，可运行完整测试 `.venv-deploy/bin/python -m pytest -q deploy/tests`。Git 不包含 `logs/` 和 `outputs/`，后文示例中的实验目录需要换成本机实际路径。

部署命令直接使用 `.venv-deploy/bin/python`，无需切换环境。即使激活了 `.venv-deploy`，项目根目录的 `uv run` 默认仍会使用 `.venv`。

## 3. P1 基础运动策略

P1 学习空载机器人的四拍 Walk、前进、后退、侧移和转身。当前 Walk 观测包含 Gait Clock，Actor 输入为 89 维，输出为 26 维关节动作。

### 3.1 Flat 训练

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --num_envs 4096 \
  --max_iterations 10000 \
  --viz none physics=newton_mjwarp
```

### 3.2 Flat 恢复训练

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint logs/rsl_rl/e1_quadruped_flat/<RUN>/model_<ITER>.pt \
  --num_envs 4096 \
  --max_iterations 2000 \
  --viz none physics=newton_mjwarp
```

### 3.3 Flat 播放

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint logs/rsl_rl/e1_quadruped_flat/<RUN>/model_<ITER>.pt \
  --num_envs 4 \
  --viz newton_gl physics=newton_mjwarp
```

### 3.4 P1 独立 Sim2Sim

只运行 89 → 26 的 Flat Walk ONNX，复用 `deploy/common/gamepad.py`。脚本独立加载训练时的关节顺序、动作缩放、观测、步态时钟和 PD 参数，无需合并策略、GRU 或机器人连接。

```bash
.venv-deploy/bin/python scripts/p1_sim2sim.py
```

默认在 `logs/rsl_rl/e1_quadruped_flat/` 下按训练目录名从新到旧查找，优先选同一次训练中编号最大的兼容 ONNX。运行 3.3 的 Play 可生成 `exported/policy_N.onnx`。要固定为当前 P2 使用的 P1，执行

```bash
.venv-deploy/bin/python scripts/p1_sim2sim.py \
  --policy logs/rsl_rl/e1_quadruped_flat/2026-12-23_10-26-33/exported/policy_9999.onnx
```

- 默认打开 MuJoCo 窗口，空载、手柄控制、持续运行，不保存数据。X 站立，等到 `STANDBY` 按 A。左摇杆控制前后和侧移，右摇杆左右控制转向。Y 阻尼，Back 重置仿真，B 退出。
- 可选 `--payload 20` 只给仿真模型加 20 kg 配重。P1 不接收质量，也没有残差补偿。
- ONNX 移动后要保留同目录的 `.onnx.data` 权重，用 `--env` 指向原实验的 `params/env.yaml`。可用 `--validate-policy-only` 离线检查模型和关节映射，用 `--test-gamepad` 单独测试手柄。

## 4. P2 负载残差训练

两种 P2 任务都冻结 P1，只训练负载残差 Actor 和对应 Critic。负载课程从低质量开始，逐步扩展到 80 kg。

**更换基础策略只改一处。** 在 [e1_quadruped_payload.py](source/e1_hourse/assets/e1_quadruped_payload.py) 中把 `NOMINAL_POLICY_PATH` 指向新 P1 导出的 TorchScript 文件，例如 `_ROOT / "policies/walk_v2/policy_9999.pt"`。保留旧文件，另开一次 P2 训练。位置和力矩任务都会自动计算 SHA256，并把路径和校验值写入 `params/env.yaml`。Play 和续训使用当前配置，运行旧检查点前请确认 P1 与原实验一致。

### 4.1 力矩残差训练

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --num_envs 4096 \
  --max_iterations 10000 \
  --viz none physics=newton_mjwarp
```

任务输出目录：

```text
logs/rsl_rl/e1_quadruped_payload_flat/
```

### 4.2 力矩残差播放

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --checkpoint logs/rsl_rl/e1_quadruped_payload_flat/<RUN>/model_<ITER>.pt \
  --num_envs 4 \
  --viz newton_gl physics=newton_mjwarp
```

固定 80 kg 播放：

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --checkpoint logs/rsl_rl/e1_quadruped_payload_flat/<RUN>/model_<ITER>.pt \
  --num_envs 4 \
  --viz newton_gl physics=newton_mjwarp 'env.events.randomize_rigid_body_mass_base.params.mass_distribution_params=[80.0,80.0]'
```

### 4.3 位置残差训练

位置残差 Actor 输出 26 维动作，按 `payload_mass / 80` 门控，当前 [任务配置](source/e1_hourse/tasks/locomotion/position_residual_flat_env_cfg.py) 中的残差尺度为 `0.15 rad`。空载时残差为零。

```bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload-Position \
  --num_envs 4096 \
  --max_iterations 10000 \
  --viz none physics=newton_mjwarp
```

当前位置残差训练结果示例：

```text
logs/rsl_rl/e1_quadruped_position_residual_flat/2026-12-25_03-15-14/
```

### 4.4 位置残差播放

播放时保持与该次训练的 `params/env.yaml` 中相同的尺度。下方旧模型使用 `0.10 rad`，播放按当前默认值训练的新模型时请去掉最后的尺度覆盖参数。

```bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload-Position \
  --checkpoint logs/rsl_rl/e1_quadruped_position_residual_flat/2026-12-25_03-15-14/model_5500.pt \
  --num_envs 4 \
  --viz newton_gl physics=newton_mjwarp env.actions.joint_pos.residual_position_scale=0.10
```

### 4.5 固定负载评估

```bash
uv run --locked --extra importers python scripts/evaluation/evaluate_payload.py \
  --checkpoint logs/rsl_rl/e1_quadruped_payload_flat/<RUN>/model_<ITER>.pt \
  --device cuda:0 \
  --payloads 0 10 20 30 40 50 60 70 80 \
  --modes nominal residual \
  --num_envs 128 \
  --seeds 1 2 3 4 5 \
  --duration 20 \
  --vx 0.4 \
  --plot \
  --output outputs/evaluation/<RUN>/model_<ITER>
```

固定刚性配重评估用于比较策略表现，不能直接证明实机额定承载能力或载人安全性。

## 5. P1 + P2 合并导出

两个导出脚本默认使用该次 P2 的 `params/env.yaml` 记录的 P1。若原文件已移动，可加 `--nominal` 指定原始 `.pt` 的副本。SHA256 与训练记录不一致时会停止导出。

### 5.1 力矩残差导出

```bash
.venv/bin/python scripts/export/export_combined.py \
  --checkpoint logs/rsl_rl/e1_quadruped_payload_flat/<RUN>/model_<ITER>.pt \
  --verify \
  --benchmark \
  --runtime-python .venv-deploy/bin/python
```

默认输出：

```text
outputs/policies/<RUN>/model_<ITER>/
```

### 5.2 位置残差导出

```bash
.venv/bin/python scripts/export/export_position_combined.py \
  --checkpoint logs/rsl_rl/e1_quadruped_position_residual_flat/2026-12-25_03-15-14/model_5500.pt \
  --verify \
  --benchmark \
  --runtime-python .venv-deploy/bin/python
```

默认输出：

```text
outputs/policies_position/2026-12-25_03-15-14/model_5500/
```

验证位置残差导出包：

```bash
.venv/bin/python scripts/export/verify_position_combined.py \
  --directory outputs/policies_position/2026-12-25_03-15-14/model_5500
```

验证力矩残差导出包：

```bash
.venv/bin/python scripts/export/verify_combined.py \
  --directory outputs/policies/<RUN>/model_<ITER>
```

位置残差和力矩残差使用不同的导出脚本。部署端根据 `policy_config.yaml` 中的 `residual_type` 自动选择后处理方式。

## 6. P3 GRU 负载估计

P3 使用 MuJoCo 生成带真实质量标签的数据，GRU 根据 0.5 秒历史估计 0～80 kg 的质量。当前 GRU 输入包含 IMU、关节状态、目标位置、位置误差和上一帧残差输出。

更换 P1 或 P2 后，必须重新采集和训练 P3。力矩残差和位置残差需要分别训练 P3，因为两种策略的动作历史不同。位置残差模式的前馈力矩始终为零。

### 6.1 力矩残差数据采集

先激活训练环境：

```bash
source .venv/bin/activate
```

```bash
python -m scripts.estimation.collect_data \
  --policy outputs/policies/2026-12-24_02-12-30/model_9999 \
  --mode dynamic \
  --episodes 360 \
  --duration 5 \
  --seed 710 \
  --gain-jitter 0.05 \
  --output outputs/estimation/datasets/torque_residual_9999_v1
```

### 6.2 位置残差数据采集

```bash
python -m scripts.estimation.collect_data \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --mode dynamic \
  --episodes 360 \
  --duration 5 \
  --seed 810 \
  --gain-jitter 0.05 \
  --output outputs/estimation/datasets/position_residual_5500_v1
```

### 6.3 位置残差 GRU 训练

```bash
python -m scripts.estimation.train_estimator \
  --dataset outputs/estimation/datasets/position_residual_5500_v1 \
  --output outputs/estimation/position_residual_5500/gru \
  --history-length 25 \
  --epochs 30 \
  --stride 6 \
  --batch-size 256 \
  --seed 814 \
  --device cpu
```

### 6.4 GRU ONNX 导出

```bash
python -m scripts.estimation.export_estimator \
  --checkpoint outputs/estimation/position_residual_5500/gru/best.pt \
  --output outputs/estimation/position_residual_5500/neural \
  --runtime-python .venv-deploy/bin/python
```

### 6.5 估计器配置

顶层配置文件需要位于：

```text
outputs/estimation/<NAME>/estimation.yaml
```

其中 `neural` 指向同目录下的 `neural/estimator_config.yaml`。当前的位置残差配置位于：

```text
outputs/estimation/position_residual_5500/estimation.yaml
```

## 7. Sim2Sim

Sim2Sim 使用 `.venv-deploy`、MuJoCo 和手柄。命令默认打开窗口、使用手柄、持续运行，不保存仿真数据。按 X 站立，等待 `STANDBY` 后按 A 进入 `LOCOMOTION`。按 B 退出，按 Y 进入阻尼，按 Back 重置。

### 7.1 位置残差加 GRU

```bash
.venv-deploy/bin/python -m deploy.sim2sim.main \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --payload 80 \
  --estimator neural \
  --estimation-config outputs/estimation/position_residual_5500/estimation.yaml
```

### 7.2 位置残差固定质量

```bash
.venv-deploy/bin/python -m deploy.sim2sim.main \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --payload 80 \
  --estimator fixed
```

### 7.3 力矩残差加 GRU

```bash
.venv-deploy/bin/python -m deploy.sim2sim.main \
  --policy outputs/policies/2026-12-24_02-12-30/model_9999 \
  --payload 80 \
  --estimator neural \
  --estimation-config outputs/estimation/2026-12-24_02-12-30/model_9999/estimation.yaml
```

### 7.4 接口检查

```bash
.venv-deploy/bin/python -m deploy.sim2sim.main \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --estimator fixed \
  --payload 0 \
  --validate-policy-only
```

`--payload` 是 MuJoCo 中的真实物理配重。GRU 不直接读取这个参数。`--estimator neural` 时，GRU 根据反馈历史实时估计质量。`--estimator fixed` 时，策略直接使用 `--payload`。

## 8. Sim2Real

Sim2Real 使用 `.venv-deploy` 和项目内的 DroidUp SDK。硬件地址与关节映射位于 `deploy/configs/robot.yaml`，仿真和实机共用 `deploy/configs/control.yaml`。当前入口默认是控制模式、GRU 估计和手柄控制。

### 8.1 离线策略检查

```bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --estimator fixed \
  --payload 0 \
  --validate-policy-only
```

### 8.2 只读反馈

```bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --monitor-imu \
  --duration 5
```

```bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --read-only
```

### 8.3 Shadow 模式

Shadow 只读取硬件反馈，不写入电机：

```bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --shadow \
  --estimator neural \
  --estimation-config outputs/estimation/position_residual_5500/estimation.yaml \
  --duration 30 \
  --log outputs/sim2real/position_shadow.jsonl
```

### 8.4 位置残差控制

位置残差策略发送目标关节位置，前馈力矩为零：

```bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --estimator neural \
  --estimation-config outputs/estimation/position_residual_5500/estimation.yaml \
  --log outputs/sim2real/position_neural_$(date +%H%M%S).jsonl
```

### 8.5 力矩残差控制

```bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy outputs/policies/2026-12-24_02-12-30/model_9999 \
  --estimator neural \
  --estimation-config outputs/estimation/2026-12-24_02-12-30/model_9999/estimation.yaml \
  --log outputs/sim2real/torque_neural_$(date +%H%M%S).jsonl
```

启动后按 X 进入站立，等待 `STANDBY` 和 `[ESTIMATE] ready`，再按 A 进入运动。按 B 退出，按 Y 进入阻尼。

实机测试应先进行空载和已知质量配重测试。自动 GRU 估计使用的是反馈历史，真实负载质量不会作为部署输入直接提供。载人测试需要独立的急停、防跌落措施和硬件限矩确认。

## 9. 常用检查

```bash
.venv-deploy/bin/python -m pytest -q deploy/tests
```

```bash
.venv-deploy/bin/python -m deploy.sim2sim.main \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --estimator fixed \
  --payload 0 \
  --validate-policy-only
```

```bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy outputs/policies_position/2026-12-25_03-15-14/model_5500 \
  --estimator fixed \
  --payload 0 \
  --validate-policy-only
```

日志中的 `policy_mass` 是送入 Actor 的质量，`raw_estimate_kg` 是 GRU 原始输出。位置残差部署的 `feedforward` 应为全零。力矩残差部署的 `feedforward` 是 P2 输出经过质量缩放后的前馈力矩。
