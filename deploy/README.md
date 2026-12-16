# E1 Payload · MuJoCo Sim2Sim

所有命令在仓库根目录运行。默认使用 P4 导出的 `model_8000`。空载和负载都使用同一个 114 → 52 的合并 ONNX。程序只在本地运行 MuJoCo，不连接机器人。

## 快速开始

本机已准备独立的 `.venv-deploy`。在有桌面和手柄的终端运行以下命令。

```bash
.venv-deploy/bin/python -m deploy.sim2sim.main --payload 0
```

先按 **X**，等终端显示 `STANDBY` 后按 **A**，再推左摇杆。换负载时退出后修改 `--payload` 重新启动。

| 输入 | 行为 |
| --- | --- |
| X | 从当前关节位置经过 2 s 余弦插值到默认站姿，进入 `STANDBY`。运动中也可返回站姿 |
| A | 只在 `STANDBY` 启动 `LOCOMOTION`。位置动作和前馈力矩在 2 s 内渐入 |
| Y | 进入 `DAMPING`，仅保留速度阻尼，机器人可能倒下 |
| Back | 重置仿真和两组动作历史，回到 `IDLE` |
| B | 退出。手柄断开也会停止仿真 |
| 左摇杆上下、左右 | 前进与后退、左右平移 |
| 右摇杆左右 | 偏航角速度。回中后不主动锁定航向 |

`IDLE` 暂停物理推进。站立和待机只使用 PD。进入运动后，松开摇杆会让指令逐渐回零，策略继续运行。手柄死区、速度范围、指令变化率和插值时间见 [control.yaml](configs/control.yaml)。默认每轴满量程为 1 m/s、1 m/s 和 1 rad/s。平移指令模长小于等于 0.2 m/s 时，平移请求归零。

```bash
# 单独查看按键和摇杆。多手柄可追加 --gamepad-index 1
.venv-deploy/bin/python -m deploy.sim2sim.main --test-gamepad

# 显示速度指令与机身实际速度
.venv-deploy/bin/python -m deploy.sim2sim.main --payload 40 --gamepad-debug
```

## 自动测试

带 `--command` 时自动执行 X → 等待站立完成 → A，无需手柄。有桌面时可直接观察运动。没有显示设备时加 `--headless`。自动模式默认 12 s，包含站立和策略渐入时间。单独指定 `--headless` 时以零速度运行策略。

```bash
# 可视化直行，参数依次为 vx、vy、wz
.venv-deploy/bin/python -m deploy.sim2sim.main --payload 40 --command 0.4 0 0

# 只测试站立和待机
.venv-deploy/bin/python -m deploy.sim2sim.main --headless --pd-only --payload 80 --duration 5

# 无窗口闭环，使用新的 .npz 文件名
.venv-deploy/bin/python -m deploy.sim2sim.main --headless --payload 80 \
  --command 0.4 0 0 --duration 12 --record outputs/sim2sim/forward80.npz
```

`--record` 在每个推进物理的策略周期开始前采样一次，退出时保存，拒绝覆盖已有文件。重置时保留累计记录时间。可用 `numpy.load` 打开。

| 字段 | 内容 |
| --- | --- |
| `time_s`、`state`、`command` | 仿真累计秒数、状态、限速后的指令 |
| `base_pose` | 世界坐标 xyz 和 wxyz 四元数 |
| `base_velocity`、`gyro` | 机身坐标系线速度和角速度 |
| `q`、`dq`、`target` | 按策略顺序排列的关节位置、速度、位置目标 |
| `obs`、`raw_actions` | 网络输入和原始输出，运动模式之外置零 |
| `joint_names`、`payload_kg` | 关节顺序和本次固定负载 |

## 模型、时序和场景

默认读取 `outputs/policies/2026-12-16_09-44-29/model_8000/`。用 `--policy 目录` 选择其他兼容的 P4 导出包，目录须同时包含 `policy_config.yaml` 和其指定的 ONNX。输出目录由 Git 忽略，换机器时请复制这两个文件或按[项目 README 第 8 节](../README.md#8-p4-双-actor-合并导出)重新导出。

- [策略](common/policy.py) 校验 ONNX 哈希和形状，按配置先裁剪再缩放观测。两段历史均反馈原始输出。质量输入与物理负载使用同一个参数，当前有效范围为 0～80 kg。空载时用 1e-6 kg 的物理质量下限，策略质量输入和前馈力矩均为零。
- [状态机](common/state_machine.py) 与 [手柄](common/gamepad.py) 可独立于 MuJoCo 使用。当前只实现仿真入口。
- [MuJoCo 接口](sim2sim/robot.py) 在内存中为训练用的 Payload XML 添加地面和足端接触配对，按负载同步缩放质量和惯量，初始高度为 0.663 m。关节和电机按名称匹配。姿态和角速度取自自由基座。
- 第 8000 轮的 `params/env.yaml` 设置每个 5 ms 执行器周期包含两个求解子步。因此每 20 ms 推理一次，每 5 ms 用最新反馈重新计算 PD，与前馈力矩相加限幅后保持两个 2.5 ms 子步。

## 新环境和回归测试

Linux 下已使用 Python 3.13 验证。独立环境避免继承训练项目对 MuJoCo 的版本限制。已有环境可跳过创建步骤。

```bash
uv venv --no-project --python 3.13 .venv-deploy
uv --no-config pip install --python .venv-deploy/bin/python -r deploy/requirements.txt pytest
.venv-deploy/bin/python -m deploy.sim2sim.main --validate-policy-only
.venv-deploy/bin/python -m pytest -q deploy/tests
```

部署测试使用默认的 P4 模型目录。SDL 虚拟手柄测试依赖 Linux pygame wheel。MuJoCo 的固定刚性配重只用于仿真，测试不包含主动移动的乘员或实机执行器。
