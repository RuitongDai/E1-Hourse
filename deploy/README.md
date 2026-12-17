# E1 Payload 部署

所有命令在仓库根目录运行。默认使用 P4 导出的 `model_8000`。空载和负载都使用同一个 114 → 52 的合并 ONNX。[Sim2Sim](#快速开始) 只在本地运行 MuJoCo。[Sim2Real](#sim2real) 默认只读，只有显式选择 `--control` 才会加载电机写入模块。

## 快速开始

本机已准备独立的 `.venv-deploy`。在有桌面和手柄的终端运行以下命令。

```bash
.venv-deploy/bin/python -m deploy.sim2sim.main --payload 0
```

先按 **X**，等终端显示 `STANDBY` 后按 **A**，再推左摇杆。换负载时退出后修改 `--payload` 重新启动。

| 输入 | 行为 |
| --- | --- |
| X | 从当前关节位置经过 2 s 余弦插值到默认站姿，进入 `STANDBY`。运动中也可返回站姿 |
| A | 只在 `STANDBY` 启动 `LOCOMOTION`。仿真配置让位置动作和前馈力矩在 0.5 s 内渐入 |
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
| `joint_names`、`payload_kg` | 关节顺序和本次仿真物理配重 |
| `estimator`、`estimate_ready` | 模式和质量输入是否可用，固定模式一直可用 |
| `policy_mass_kg`、`raw_estimate_kg` | 送入策略的质量和滤波前估计值。固定模式或估计未就绪时，原始估计值为 NaN |
| `feedforward` | 26 维渐入后的前馈指令，单位 N·m |

## 模型、时序和场景

默认读取 `outputs/policies/2026-12-16_09-44-29/model_8000/`。用 `--policy 目录` 选择其他兼容的 P4 导出包，目录须同时包含 `policy_config.yaml` 和其指定的 ONNX。输出目录由 Git 忽略，换机器时请复制这两个文件或按[项目 README 第 8 节](../README.md#8-p4-双-actor-合并导出)重新导出。

- [策略](common/policy.py) 校验 ONNX 哈希和形状，按配置先裁剪再缩放观测。两段历史均反馈原始输出。默认使用物理配重作为策略质量输入，当前有效范围为 0～80 kg。物理空载使用 1e-6 kg 的质量下限。当策略输入为 0 kg 时，前馈力矩为零。
- [状态机](common/state_machine.py) 与 [手柄](common/gamepad.py) 可独立于 MuJoCo 使用。仿真和真机共用手柄、状态机和策略推理，分别读取控制配置。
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

## Sim2Real

[入口](sim2real/main.py) 默认读取一帧状态，运行一次合并策略并退出。省略模式等价于 `--read-only`。只读和影子模式均不会发送电机命令，也不会接管或停止其他程序对机器人的控制。没有新增航向保持。

### 环境和迁移

当前项目内的 [DroidUp SDK](sdk/README.md) 已独立打包，`.venv-deploy` 使用可编辑安装。本机可以直接执行下方验证。迁移真机客户端时复制完整的 `deploy/`、P4 的 `policy_config.yaml` 和同目录 ONNX，在新项目根目录重建虚拟环境。保留默认模型相对路径，或通过 `--policy 目录` 指定模型目录。仿真还需要训练项目里的 MJCF 及网格资源。

```bash
# 仅在新机器或缺少环境时创建
uv venv --no-project --python 3.13 .venv-deploy

# 在仓库根目录安装，已有环境可从这里开始
uv --no-config pip install --python .venv-deploy/bin/python -r deploy/requirements-real.txt pytest
uv --no-config pip check --python .venv-deploy/bin/python
.venv-deploy/bin/python -I -c 'import droidup; print(droidup.__file__)'
.venv-deploy/bin/python -m pytest -q deploy/tests/test_sim2real.py
```

最后两条命令应显示当前项目内的 `deploy/sdk/droidup/__init__.py` 并执行离线测试。测试使用 SDK 的 Protobuf 编解码和内存模拟的前后控制器。移动仓库后重新安装本地 SDK 以更新可编辑路径。SDK 文件保留了原厂许可声明，公开仓库或向外部分发前请核对许可范围。

### 从离线验证开始

```bash
# 均不连接机器人
.venv-deploy/bin/python -m deploy.sim2real.main --validate-policy-only
.venv-deploy/bin/python -m deploy.sim2real.main --test-gamepad
```

[硬件映射](configs/robot_config.json) 沿用原 E1 的两个控制器。运行联网命令前先确认地址和设备对应关系。

| 模块 | 默认地址 | 反馈 |
| --- | --- | --- |
| 前半身 | `192.168.254.101:50051` | 13 个关节，含前腰 |
| 后半身 | `192.168.254.100:50051` | 13 个关节，含后腰和后部 IMU |

以下命令会连接设备读取反馈，均不写入电机。网络接口为原 SDK 的明文 gRPC。

```bash
# 只读后半身 IMU。无需策略和手柄
.venv-deploy/bin/python -m deploy.sim2real.main --monitor-imu --duration 5

# 两端关节、IMU 和单帧推理。默认 payload 为 0 kg
.venv-deploy/bin/python -m deploy.sim2real.main --read-only

# 连续读取并推理，记录 30 秒，不下发指令
.venv-deploy/bin/python -m deploy.sim2real.main --shadow --duration 30 \
  --log outputs/sim2real/shadow_0kg.jsonl

# 仅在策略输入中设置名义负载与速度，验证两组历史动作和前馈换算
.venv-deploy/bin/python -m deploy.sim2real.main --shadow --payload 40 \
  --command 0.4 0 0 --duration 10 --log outputs/sim2real/shadow_40kg.jsonl

# 手柄演练 X → 等待 STANDBY → A → Y → B，状态只在本地变化
.venv-deploy/bin/python -m deploy.sim2real.main --shadow --gamepad --duration 60
```

`--shadow` 默认 30 s，直接采用固定速度指令，默认全零。加 `--gamepad` 后才经过手柄限速、站姿插值和策略渐入。影子模式的动作历史来自策略输出，机器人不会执行这些目标，因此只能验证数据通路、映射、数值和时序，不能验证闭环步态。`--payload` 是手动输入的千克数，程序不估计实际质量。

### 核对反馈和日志

- [关节映射](sim2real/joint_mapping.py) 校验两个控制器的 `sdk_order`、关节名称和 `policy_indices`。沿用既有接口约定，反馈角度为 rad，角速度为 rad/s，设备的 `pmin/pmax` 从度换算为 rad。两个 `mwr` 均反号。零偏只作用于位置，速度和前馈力矩只换方向和顺序。
- 后部陀螺仪换轴为 `[wz, wy, -wx]`，机身水平时检查 `gravity` 是否接近 `[0, 0, -1]`。核对静止时的 `gyro`、关节方向、零点、默认姿态、限位和前后模块对应关系。空载的 `feedforward` 应全为零。
- 核对 `stamps` 中前后 `system_tic` 和后部 `imu_stamp` 是否各自持续前进。首帧 `advanced=false` 正常。时钟来自不同设备，不能直接相减来判断同步。默认反馈间隔上限为 0.1 s，单次读写超时 0.1 s，连接和配置查询超时 3 s。
- `--log` 只创建新文件。JSONL 记录每帧的原始 IMU、换轴结果、每个模块的 RPC 耗时、关节状态、策略输入输出、目标和前馈。顶层向量按策略顺序排列，`modules` 中的目标已按各模块硬件顺序排列并裁剪，`clipped_indices` 为被裁剪的电机下标。`sent` 表示收到 RPC 响应，不能证明固件实际执行了前馈。
- `[RESULT]` 的 `work_ms` 和 `max_ms` 是平均和最慢处理时间，包含日志写入，`over_budget` 统计超过周期预算的次数。当前目标周期为 20 ms。请留意超时、时间戳倒退、非预期裁剪及异常的位置偏差。

### 控制模式的边界

`--control` 是唯一可能发送电机命令的模式，必须使用手柄，禁止固定 `--command` 输入。请先完成只读核对，并在具备独立急停和防跌落措施的无人、无载测试条件下检查硬件参数。当前配置与流程尚未在这台实机上验证。

- 真机使用 [control_real.yaml](configs/control_real.yaml)，与仿真配置分离。沿用原项目的 2 s 站立插值、2 s 策略渐入和速度变化率。驱动参数取自旧 E1 配置，按 SDK 顺序排列。与策略参数一致只能说明配置匹配。
- 启动后进入 `IDLE`，此时不写入。反馈时钟均已前进且姿态检查通过后，X 才会开始发送站立指令。A 只在 `STANDBY` 进入 `LOCOMOTION`。Y 请求阻尼，B 退出，Back 在真机端不重置姿态。阻尼可能使机身失去支撑。
- 默认 `feedforward_verified: false`。非零负载的控制请求会在连接之前被拒绝。待确认前后固件在当前位置模式下的前馈力矩单位、符号、PD 叠加及最终限幅后，才可将该项标记为已验证。空载仍发送位置控制指令。
- 进入控制后，手柄断开、反馈异常、RPC 失败或退出时，程序会分别尝试向两端发送阻尼。前后 RPC 依次执行，一侧可能已收到命令而另一侧失败。通信中断或进程被强制终止时无法保证退出命令送达。部署前需独立核对固件看门狗和急停行为。离线测试不验证实机承载或载人能力。

## P7 未知负载

P4 合并策略继续使用原来的 114 → 52 接口。先按[项目 README 第 11 节](../README.md#11-p7-未知负载估计)准备估计器，或从训练机复制以下产物，保留相对路径。Git 忽略 `outputs/`，只复制代码时仍可使用原来的 `fixed` 模式。

| 文件 | 使用模式 |
| --- | --- |
| `outputs/estimation/static/estimator.yaml` | `static`、`hybrid` |
| `outputs/estimation/neural/estimator_config.yaml` 和同目录的 `estimator.onnx` | `neural`、`hybrid` |

[估计器配置](configs/estimation.yaml)中的路径相对于配置文件。可用 `--estimation-config 路径` 指定副本。程序会核对策略模型哈希、关节顺序、推理周期、质量范围、特征布局以及神经网络哈希和形状。修改站姿、控制增益、关节零位或载荷安装位置后，应重新标定并评估。

### 仿真操作

```bash
# 手柄模式。60 kg 是仿真世界中的配重
.venv-deploy/bin/python -m deploy.sim2sim.main --payload 60 --estimator hybrid --gamepad-debug

# A 方案只在站立时估计。用 neural 可单独测试 B 方案
.venv-deploy/bin/python -m deploy.sim2sim.main --headless --payload 60 --estimator static \
  --command 0.4 0 0 --duration 13 --record outputs/sim2sim/static60.npz

# 已知输入错配对照。仿真配重 60 kg，策略以 50 kg 计算
.venv-deploy/bin/python -m deploy.sim2sim.main --headless --payload 60 --policy-mass 50 \
  --command 0.4 0 0 --duration 13
```

1. 按 **X** 站起，进入 `STANDBY` 后继续等待终端显示 `[ESTIMATE] ready`。自动估计需要连续 50 帧约 1 s 的稳定反馈。过早按 **A** 会被忽略，等就绪后再按。无手柄模式会自动等待。
2. 按 **A** 进入运动。静态模式固定质量，神经网络模式和混合模式每 20 ms 更新一次，滤波系数 0.10，最大变化率 10 kg/s。混合模式将修正范围限制在静态初值上下 10 kg。起步时估计值不超过 3 kg 就按空载锁定，本次行走保持零补偿。小配重可能被判为空载。
3. 程序假设一次行走中配重不变。重新按 **X**、进入阻尼、重置或退出都会清除估计与历史。重新站稳后再估重。仿真更换实际配重需重新启动。

检查记录时只在 `state == "LOCOMOTION"` 的帧比较 `obs[:, -1]` 与 `policy_mass_kg / 80`。前馈使用同一个比例，起步还要乘动作渐入系数。`--policy-mass` 只允许与固定模式搭配。

### 真机只读影子模式

```bash
# 离线检查 P4 和 P7 模型，不连接设备
.venv-deploy/bin/python -m deploy.sim2real.main --validate-policy-only --estimator hybrid

# 以下命令会读取硬件反馈。仅在已核对设备地址、站姿和控制参数时用于记录
.venv-deploy/bin/python -m deploy.sim2real.main --shadow --estimator static \
  --duration 10 --log outputs/sim2real/estimate_static.jsonl
```

自动估计仅允许离线校验与 `--shadow`，不能搭配 `--payload`、单帧 `--read-only` 或 `--control`。不带手柄时，只检查站姿估重。程序假设其他控制器已按同一默认姿态和 PD 参数保持站立，自己不会发出站立命令。反馈不满足静止条件时显示 `WAIT_STAND`。JSONL 中的 `payload_kg` 是策略使用的质量，`raw_estimate_kg` 是滤波前的值，`estimate_ready` 标识估计是否就绪。

使用 `--shadow --gamepad --estimator hybrid` 可以在本地演练状态切换。运动阶段的历史目标角和前馈来自本地推理，无法确认硬件执行了这些指令。影子模式只用于检查数据和接口，不能证明动态估重或载人控制有效。
