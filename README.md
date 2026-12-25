# E1-Hourse

E1 四足机器人负载控制项目。使用 Isaac Lab、RSL-RL PPO、MuJoCo 和 DroidUp SDK，训练基础运动 Actor、负载残差 Actor，并在部署时用负载估计器提供质量输入。

![E1 负载控制架构](docs/e1-architecture.png)

## 项目流程

| 阶段 | 作用 | 输出 |
| --- | --- | --- |
| P1 Locomotion | 空载四拍 Walk 基础运动 | 26 维关节位置动作 |
| P2 Payload Residual | 冻结 P1，学习负载动力学补偿 | 26 维残差输出 |
| P3 Payload Estimation | 根据反馈和历史控制量估计质量 | GRU 历史估计器 |
| Deploy | 合并推理并接入仿真或实机 | 目标位置和残差前馈力矩 |

部署时，基础 Actor 负责运动，残差 Actor 根据质量输入输出补偿力矩。当前 Walk 部署统一使用带 Gait Clock 的 116 -> 52 接口。

[算法与代码说明](docs/algorithm.md) · [评估与历史结果](docs/evaluation.md) · [部署实现](deploy/README.md)

## 1. 环境配置

项目需要同级 Isaac Lab 目录。

~~~text
/home/dai/dog/
├── IsaacLab/
└── E1-Hourse/
~~~

训练环境使用 Python 3.12，部署环境使用独立的 Python 3.13。

### 1.1 Isaac Lab 训练环境

~~~bash
cd /home/dai/dog/E1-Hourse
uv sync --locked --extra importers
uv run --locked --extra importers isaaclab list_envs --keyword E1-Quadruped
uv run --locked --extra importers pytest -q
~~~

Isaac Lab 地面和材质资源需要本地缓存或可访问的资源服务。

### 1.2 部署环境

~~~bash
uv venv --no-project --python 3.13 .venv-deploy
uv --no-config pip install --python .venv-deploy/bin/python \
  -r deploy/requirements-real.txt pytest
uv --no-config pip check --python .venv-deploy/bin/python
.venv-deploy/bin/python -m pytest -q deploy/tests
~~~

只使用 Sim2Sim 时可以安装 deploy/requirements.txt。独立 DroidUp SDK 位于 deploy/sdk。

## 2. 训练变量

~~~bash
P1_RUN=2026-12-23_10-26-33
P1_ITER=9999
P2_RUN=你的P2训练时间戳
P2_ITER=9999

P1_CKPT=logs/rsl_rl/e1_quadruped_flat/$P1_RUN/model_$P1_ITER.pt
P2_DIR=logs/rsl_rl/e1_quadruped_payload_flat/$P2_RUN
P2_CKPT=$P2_DIR/model_$P2_ITER.pt
POLICY=outputs/policies/$P2_RUN/model_$P2_ITER
EST=outputs/estimation/$P2_RUN/model_$P2_ITER
~~~

P1 冻结导出文件位于 source/e1_hourse/assets/E1_Quadruped/policies/walk。更换 P1 后，需要同步冻结文件，重新训练 P2，并重新训练 P3。

## 3. P1 基础运动策略

P1 学习空载机器人的全方向运动和四拍 Walk。Flat Actor 使用 89 维观测，其中包含两维 Gait Clock。P2 使用 Flat P1。

### 3.1 Flat Train

~~~bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --num_envs 4096 --max_iterations 10000 \
  --viz none physics=newton_mjwarp
~~~

### 3.2 Rough Train

~~~bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Rough-E1-Quadruped \
  --num_envs 4096 --max_iterations 20000 \
  --viz none physics=newton_mjwarp
~~~

### 3.3 P1 Resume

~~~bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint latest --num_envs 4096 --max_iterations 2000 \
  --viz none physics=newton_mjwarp
~~~

也可以指定具体的 model_*.pt。

### 3.4 P1 Play

~~~bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped \
  --checkpoint latest --num_envs 4 \
  --viz newton_gl physics=newton_mjwarp
~~~

无图形界面时使用 --viz none。Play 会在训练目录旁生成 exported。

## 4. P2 负载残差策略

P2 冻结 P1，只更新残差 Actor 和 Critic。负载课程默认从 0～20 kg 开始，通过成功率逐步提高到 80 kg。

### 4.1 P2 Train

~~~bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --num_envs 4096 --max_iterations 10000 \
  --viz none physics=newton_mjwarp
~~~

小规模检查：

~~~bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --num_envs 16 --max_iterations 2 --experiment_name p2_smoke \
  --viz none physics=newton_mjwarp
~~~

### 4.2 P2 Resume

~~~bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --checkpoint "$P2_CKPT" \
  --num_envs 4096 --max_iterations 2000 \
  --viz none physics=newton_mjwarp
~~~

课程上限需要按日志中的 Curriculum/payload_levels 手动恢复。例如从 40 kg 继续：

~~~bash
uv run --locked --extra importers isaaclab train \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --checkpoint "$P2_CKPT" --num_envs 4096 --max_iterations 2000 \
  --viz none physics=newton_mjwarp \
  'env.events.randomize_rigid_body_mass_base.params.mass_distribution_params=[0.0,40.0]'
~~~

### 4.3 P2 Play

~~~bash
uv run --locked --extra importers isaaclab play \
  --rl_library rsl_rl \
  --task RobotLab-Isaac-Velocity-Flat-E1-Quadruped-Payload \
  --checkpoint "$P2_CKPT" --num_envs 4 \
  --viz newton_gl physics=newton_mjwarp
~~~

固定 40 kg 回放时增加课程参数：

~~~bash
'env.events.randomize_rigid_body_mass_base.params.mass_distribution_params=[40.0,40.0]'
~~~

### 4.4 P2 固定负载评估

~~~bash
uv run --locked --extra importers python scripts/evaluation/evaluate_payload.py \
  --checkpoint "$P2_CKPT" --device cuda:0 \
  --payloads 0 10 20 30 40 50 60 70 80 \
  --modes nominal residual --num_envs 128 \
  --seeds 1 2 3 4 5 --duration 20 --vx 0.4 --plot \
  --output "outputs/evaluation/$P2_RUN/model_$P2_ITER"
~~~

固定刚性配重评估不能直接说明实机额定承载能力或载人安全性。

## 5. 双 Actor 合并导出

部署使用单个合并 ONNX。

~~~bash
.venv/bin/python scripts/export/export_combined.py \
  --checkpoint "$P2_CKPT" --verify --benchmark \
  --runtime-python .venv-deploy/bin/python
~~~

默认输出目录为 `$POLICY`，其中包含 ONNX、policy_config.yaml、TorchScript 和验证报告。

~~~bash
.venv/bin/python scripts/export/verify_combined.py \
  --directory "$POLICY"
~~~

部署启动时应显示 116 -> 52。旧版无时钟模型不再兼容。

## 6. P3 负载估计

P3 不使用 PPO。当前版本只训练 GRU 历史负载估计器。MuJoCo 采集带真实质量标签的数据，GRU 根据 IMU、关节状态、目标位置、位置误差和上一帧残差力矩估计 0～80 kg 的负载。

当前新步态策略使用：

~~~text
outputs/policies/2026-12-24_02-12-30/model_9999
~~~

P3 输出统一保存到：

~~~text
outputs/estimation/2026-12-24_02-12-30/model_9999
~~~

### 6.1 数据采集

~~~bash
.venv-deploy/bin/python -m scripts.estimation.collect_data \
  --policy outputs/policies/2026-12-24_02-12-30/model_9999 \
  --episodes 360 \
  --duration 5 \
  --output outputs/estimation/2026-12-24_02-12-30/model_9999/data
~~~

### 6.2 训练 GRU 和导出 ONNX

~~~bash
.venv/bin/python -m scripts.estimation.train_estimator \
  --dataset outputs/estimation/2026-12-24_02-12-30/model_9999/data \
  --epochs 30 \
  --output outputs/estimation/2026-12-24_02-12-30/model_9999/gru

.venv/bin/python -m scripts.estimation.export_estimator \
  --checkpoint outputs/estimation/2026-12-24_02-12-30/model_9999/gru/best.pt \
  --output outputs/estimation/2026-12-24_02-12-30/model_9999/neural \
  --runtime-python .venv-deploy/bin/python
~~~

生成部署配置：

~~~bash
cp deploy/configs/estimation.yaml \
  outputs/estimation/2026-12-24_02-12-30/model_9999/estimation.yaml

sed -i 's#../../outputs/estimation/##g' \
  outputs/estimation/2026-12-24_02-12-30/model_9999/estimation.yaml
~~~

### 6.3 P3 闭环验证

只比较真实质量和 GRU 估计：

~~~bash
.venv-deploy/bin/python -m scripts.estimation.evaluate_closed_loop \
  --policy outputs/policies/2026-12-24_02-12-30/model_9999 \
  --estimation-config outputs/estimation/2026-12-24_02-12-30/model_9999/estimation.yaml \
  --methods oracle neural \
  --payloads 0 10 20 30 40 50 60 70 80 \
  --command 0.4 0 0 \
  --duration 10 \
  --output outputs/estimation/2026-12-24_02-12-30/model_9999/closed_loop_neural
~~~

80 kg 的纯 GRU 闭环验证：

~~~bash
.venv-deploy/bin/python -m deploy.sim2sim.main \
  --policy outputs/policies/2026-12-24_02-12-30/model_9999 \
  --payload 80 \
  --mass-mode neural \
  --estimation-config outputs/estimation/2026-12-24_02-12-30/model_9999/estimation.yaml
~~~

该命令打开 MuJoCo 窗口并使用手柄。按 X 站立，等待 `STANDBY` 后按 A 进入 `LOCOMOTION`。不指定 `--duration` 时会持续运行，按 B 退出或关闭 MuJoCo 窗口。`--payload` 是仿真中的真实物理配重，GRU 不直接读取它。

P3 部署只使用 `--mass-mode neural`。不需要执行 `scripts.estimation.fit_static`，也不使用 `--mass-mode static` 或 `--mass-mode hybrid`。

更换 P1 或 P2 后，必须重新采集和训练 P3。估计器会校验合并 ONNX 哈希、关节顺序、观测布局和控制周期。

## 7. Sim2Sim 部署

Sim2Sim 使用 `.venv-deploy`、MuJoCo、合并 ONNX 和手柄。当前部署只使用 GRU 负载估计器。

### 7.1 手柄模式

空载测试：

~~~bash
.venv-deploy/bin/python -m deploy.sim2sim.main \
  --policy outputs/policies/2026-12-24_02-12-30/model_9999 \
  --payload 0 \
  --mass-mode neural \
  --estimation-config outputs/estimation/2026-12-24_02-12-30/model_9999/estimation.yaml
~~~

80 kg 仿真负载测试：

~~~bash
.venv-deploy/bin/python -m deploy.sim2sim.main \
  --policy outputs/policies/2026-12-24_02-12-30/model_9999 \
  --payload 80 \
  --mass-mode neural \
  --estimation-config outputs/estimation/2026-12-24_02-12-30/model_9999/estimation.yaml
~~~

命令不包含 `--headless`，因此会打开 MuJoCo 窗口。命令不包含 `--command`，速度完全由手柄控制。命令不包含 `--duration`，会持续运行，按 B 退出或关闭窗口。命令不包含 `--record`，不会保存仿真数据。

按 X 站立，等待 `STANDBY` 后按 A 进入 `LOCOMOTION`。左摇杆控制前进、后退和侧移，右摇杆控制转向。Y 进入阻尼，Back 重置仿真。

`--payload` 只设置 MuJoCo 中的真实物理配重。GRU 根据 IMU、关节状态、目标位置、关节误差和上一帧残差力矩实时估计质量。`STANDBY` 阶段会先收集约 1 秒的静止历史并运行一次 GRU，得到进入运动前的初值。进入 `LOCOMOTION` 后，GRU 每个策略周期继续更新估计值。Sim2Sim 默认每 1 秒打印一次当前策略质量和 GRU 原始估计值，需要更高频率时可增加 `--estimate-print-interval 0.2`。

## 8. Sim2Real 部署

Sim2Real 使用 .venv-deploy 和独立 DroidUp SDK。硬件地址和关节映射位于 deploy/configs/robot.yaml，仿真和实机控制参数统一位于 deploy/configs/control.yaml，其中 `real:` 区块保存实机覆盖项。

Sim2Sim 使用 `control.yaml` 的顶层参数。Sim2Real 自动叠加其中的 `real:` 区块，因此不再使用单独的 `control_real.yaml`。

### 8.1 离线检查

~~~bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy "$POLICY" --validate-policy-only
.venv-deploy/bin/python -m pytest -q deploy/tests/test_sim2real.py
~~~

### 8.2 实机反馈和 Shadow

下面的命令只读取反馈，不下发电机指令。

~~~bash
.venv-deploy/bin/python -m deploy.sim2real.main --policy "$POLICY" --read-only
.venv-deploy/bin/python -m deploy.sim2real.main --monitor-imu --duration 5
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy "$POLICY" --shadow --payload 0 --duration 30 \
  --log outputs/sim2real/shadow.jsonl
~~~

### 8.3 空载控制

确认反馈、关节映射、手柄、独立急停和防跌落措施都正常后，才进入控制模式。

~~~bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy "$POLICY" --control --payload 0 \
  --log outputs/sim2real/control.jsonl
~~~

### 8.4 自动负载估计和残差补偿

**实机写入**　实际空载时 GRU 也可能产生非零前馈。启用前需验证估重误差、固件前馈单位和方向、PD 叠加及最终限幅。配置中 `feedforward_verified: false` 会阻止自动控制。详见[实机控制边界](deploy/README.md#控制模式的边界)。

~~~bash
.venv-deploy/bin/python -m deploy.sim2real.main \
  --policy "$POLICY" --control --mass-mode neural \
  --estimation-config "$EST/estimation.yaml" \
  --log outputs/sim2real/neural.jsonl
~~~

| 按键 | 功能 |
| --- | --- |
| X | 插值到默认站姿 |
| A | 从 STANDBY 进入 LOCOMOTION |
| Y | 进入阻尼 |
| B | 退出并尝试发送阻尼 |

实机测试应先空载，再使用已知质量的固定配重。不要直接进行载人测试。

## 9. 代码位置

~~~text
source/e1_hourse/                 # Isaac Lab 任务、模型和冻结 P1
scripts/evaluation/               # P2 固定负载评估
scripts/export/                   # 双 Actor 合并导出和验证
scripts/estimation/               # P3 数据、训练、导出和闭环评估
deploy/common/                    # 手柄、状态机、观测、推理和估重
deploy/sim2sim/                   # MuJoCo 部署
deploy/sim2real/                  # DroidUp 实机部署
deploy/configs/                   # 控制、设备和估计器配置
deploy/sdk/                       # 独立 DroidUp SDK
~~~
