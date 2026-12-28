# E1 负载控制算法与代码

[返回操作手册](../README.md) · [实验方法与结果](evaluation.md) · [部署实现](../deploy/README.md#代码入口)

仓库已包含带时钟的 P1，可直接按 README 第 4 节从头训练 P2。随后做固定质量对照、合并导出和 Sim2Sim，最后用选定的合并模型采集 P3 数据。旧版 87 维 P1 和 140 维残差检查点与本版输入不兼容。旧版 114 维合并包仍可用原配估计器部署。

## P1 基础运动策略

Flat 和 Rough 共用空载模型 `E1_Quadruped.xml`，关闭额外负载和负载课程。下游 P2 使用 Flat。平地策略在原有 87 维观测末尾加入 [Gait Clock](../source/e1_hourse/tasks/locomotion/mdp/gait_clock.py) 的正弦、余弦，Actor 和 Critic 共用相位。1.5 Hz 四拍 Walk 依次抬左前、右后、右前、左后，目标支撑占比 75%。周期接触奖励权重为 0.6，无转向时乘 0.3。脚的落点和运动幅度由 PPO 学习。

Flat 的 Actor 输入为 89 维，Critic 额外读取 3 维机身线速度。Actor 输出 26 维位置动作。Rough 还使用地形观测，P2 加载的是 Flat 模型。

- [机器人和关节配置](../source/e1_hourse/assets/e1_quadruped.py) 定义模型路径、关节顺序、PD 参数和动作缩放。
- [基础环境](../source/e1_hourse/tasks/locomotion/velocity_env_cfg.py) 定义观测、动作、事件、奖励和仿真步长。
- [Rough 配置](../source/e1_hourse/tasks/locomotion/rough_env_cfg.py) 定义四足任务的奖励权重和随机化参数。[Flat 配置](../source/e1_hourse/tasks/locomotion/flat_env_cfg.py) 继承该配置并切换到平地。
- [PPO 配置](../source/e1_hourse/tasks/locomotion/agents/rsl_rl_ppo_cfg.py) 定义网络结构、学习率、迭代次数和保存频率。

### 冻结模型的来源

当前冻结的 P1 来自 `logs/rsl_rl/e1_quadruped_flat/2026-12-23_10-26-33/exported/policy_9999.pt`。同批的 TorchScript、ONNX 和外部权重已复制到 [policies/walk](../source/e1_hourse/assets/E1_Quadruped/policies/walk/)，训练无需原日志。旧文件保留在 `policies/nominal/`。

首次运行省略 `--checkpoint`。更换兼容的 P1 时，将新的 TorchScript 文件放在独立目录，只改 [NOMINAL_POLICY_PATH](../source/e1_hourse/assets/e1_quadruped_payload.py)。两种 P2 任务会自动记录路径和 SHA256。核对关节顺序、观测、时钟参数与动作缩放后，重新训练 P2 并采集 P3 数据。保留原文件便于复现旧实验。

## P2 负载残差策略

- [冻结策略](../source/e1_hourse/tasks/locomotion/mdp/nominal_policy.py) 使用 [P1 导出文件](../source/e1_hourse/assets/E1_Quadruped/policies/walk/) 中的 `policy_9999.pt` 批量推理。它与指定的 `policy_9999.onnx` 和外部权重 `.onnx.data` 来自同一次导出。任务检查 TorchScript 文件的 SHA-256，测试逐层核对 ONNX 权重。
- [环境](../source/e1_hourse/tasks/locomotion/payload_flat_env_cfg.py) 和 [机器人配置](../source/e1_hourse/assets/e1_quadruped_payload.py) 仅用于 Payload。固定在基座上方 0.13 m 的 `payload_link` 模拟刚性配重。每回合重置时按绝对质量设置负载并缩放惯量。它没有模拟乘员主动移动。
- [观测](../source/e1_hourse/tasks/locomotion/mdp/payload_observations.py) 按顺序拼接 P1 的 89 维观测、当前 26 维 P1 动作、上一帧 26 维补偿原始动作、1 维归一化质量。P1 观测中的历史动作只取 P1 自己的输出。Critic 在 92 维无噪声观测上增加质量、上一帧 P1 动作、机身高度、四足接触和归一化执行力矩，共 150 维。
- [PPO](../source/e1_hourse/tasks/locomotion/agents/payload_ppo_cfg.py) 只更新补偿 Actor 和 Critic。**回放导出的 P2 模型仅包含 142 → 26 的补偿策略**，使用时还需要 P1 和下方的力矩计算。要在一次推理中运行两个 Actor，请按[合并导出步骤](../README.md#5-双-actor-合并导出)合并导出。

### 位置目标、前馈与负载课程

[动作模块](../source/e1_hourse/tasks/locomotion/mdp/payload_actions.py) 每 20 ms 更新一次目标，沿用 P1 关节顺序、位置缩放和限位。显式 PD 每 5 ms 用当前关节状态计算力矩。以下计算按关节进行。

```text
q_target = clip_position(q_default + action_scale * a_P1)
delta_tau = clip(mass_kg / 80, 0, 1) * 0.5 * tau_limit * tanh(a_P2)
tau = clip(Kp * (q_target - q) - Kd * dq + delta_tau, -tau_limit, tau_limit)
```

仿真将零质量钳制到 1e-6 kg，动作模块将该值视作零。空载时补偿严格为零。原 Flat 使用隐式 PD，Payload 使用显式 PD，两者的瞬时力矩可能有差异。当前 Isaac Lab 版本提示显式执行器的这条执行路径已弃用，升级时应重新核对限幅和空载对照。

[奖励](../source/e1_hourse/tasks/locomotion/mdp/payload_rewards.py) 增加 0.658 m 的高度目标、机身俯仰、补偿幅度与变化、关节位置误差，以及请求力矩超过上限 90% 的惩罚。

[负载课程](../source/e1_hourse/tasks/locomotion/mdp/payload_curriculum.py) 默认从 0～20 kg 开始，每 10000 个控制步检查一次。初始分组为 0～2、2～10、10～20 kg，随后每 10 kg 增加一组。每组至少积累 64 个回合才评估。成功回合须完成至少 95% 时长、无提前失败，且线速度与角速度两项归一化平均跟踪得分均达到 0.75。连续两个评估窗口各组成功率均达到 90% 时，上限提高 10 kg，最高 80 kg。

### 探索与监控

P2 的高斯探索标准差初始值为 0.3，采样时限制在 0.05～0.5，熵系数为 0.0001。每 500 轮保存一次检查点。旧检查点会恢复原来的网络和优化器参数，限制探索噪声无法直接修正已经饱和的网络输出。建议保留旧实验，从头训练新版 P2。

训练终端和 TensorBoard 每轮记录以下指标。饱和率按全部环境、控制步和关节统计，取值为 0～1。计算在负载和力矩缩放之前进行，电机力矩是否达到上限需要另行检查。

| 指标 | 含义 |
| --- | --- |
| `Policy/mean_std` | 各关节实际采样标准差的均值 |
| `Payload/action_saturation_rate` | 加入探索噪声后，动作经过 tanh 的绝对值超过 0.95 的比例 |
| `Payload/mean_saturation_rate` | 在同一批观测上，去掉采样噪声后超过相同阈值的比例 |
| `Payload/actor_mean` | 补偿 Actor 的原始输出均值，保留正负号 |
| `Payload/actor_abs_mean` | 补偿 Actor 的原始输出绝对值均值，避免正负抵消 |

## 合并模型接口

[组合网络](../scripts/export/combined_policy.py) 接受已预处理的 `obs`，形状为 `[1, 116]`。以下切片均为左闭右开。按 YAML 中的 `joint_names` 排列所有关节向量，在模型外先裁剪再缩放，不要重复处理已缩放的观测。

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
- 模型外按上方的 PD 公式计算位置目标及前馈力矩，参考 [`postprocess()`](../deploy/common/controller.py)。当策略输入质量为 0 kg 时，补偿力矩归零。P2 原始输出仍可非零。
- 策略周期为 20 ms，仿真 PD 周期为 5 ms。外部控制器负责 PD、力矩相加和限幅。YAML 中的增益与力矩限值取自训练仿真，数据一致性测试不能替代闭环验证或实机能力验证。

[部署推理](../deploy/common/policy.py) 读取 YAML 中的 `gait_clock`、`command_ranges` 和 `control.policy_dt`。进入运动时从第 0 步开始，按 `phase = (step × 0.02 × 1.5) % 1` 计算。平移指令模长大于 0.1 m/s 或偏航速度绝对值大于 0.1 rad/s 时输出 `[sin(2π phase), cos(2π phase)]`。判断使用实际送给策略的指令。停步时输出两个零，内部步数继续增加。状态机重置策略时清空时钟和两段历史。时钟只在模型外计算一次，两个 Actor 都看到同一相位。

## P3 负载估计

P3 固定 P1 和 P2。估计器在模型外计算质量，替换合并观测最后一维的质量来源，同时决定前馈缩放。MuJoCo 自动估计时，`--payload` 只设置仿真物理配重并提供评估真值。**估计器绑定合并 ONNX 的 SHA-256，新版还校验时钟参数**，换用 Walk 后须重新采集和拟合，不能只改哈希。

两个部署入口都支持 `--mass-mode`，与 `--estimator` 等价。

| `--estimator` | 站立阶段 | 运动阶段 |
| --- | --- | --- |
| `fixed` 默认 | 使用 `--payload`，可用 仿真参数 `--policy-mass` 单独指定策略质量 | 固定，用于已知质量或错配对照 |
| `static` 方案 A | 50 帧稳定站姿做回归 | 保持起步时的估计值 |
| `neural` 方案 B | 在 50 帧稳定站姿的最后 25 帧运行 GRU | 每步使用最近 25 帧更新 |
| `hybrid` | 方案 A 初始化 | 方案 B 修正，限制在初值上下 10 kg 内 |

[特征](../deploy/common/estimation/features.py) 每帧 139 维，按策略关节顺序拼接角速度、投影重力、限速后指令、关节位置和速度、上一步目标角、当前角减上一步目标角、上一步前馈。目标角和前馈都取渐入后的值。真实质量和人为设置的策略质量单独保存在数据文件中。GRU 输入为 `[1,25,139]`，包含 0.5 s 的历史。ONNX 内含标准化和归一化质量输出。

### 训练数据与推理

[采集脚本](../scripts/estimation/collect_data.py) 使用 MuJoCo 和 ONNX Runtime。[拟合与神经网络训练](../source/e1_hourse/payload_estimation/) 使用训练环境。用同一批动态回合的站立段拟合静态回归，用完整序列训练 GRU。

- 每 10 个回合按 8/1/1 划分训练、验证、测试。先站立 80 帧，丢弃前 30 帧，再执行最多 5 s 随机指令。采集随机化刚度、摩擦、阻尼、关节偏置和传感器噪声，允许策略输入与真实质量不同。
- 静态模型按验证集 MAE 在四膝平均误差、关节误差岭回归、多信号岭回归中选择。GRU 保存最佳权重和末轮权重。导出使用部署解释器对比 32 组 PyTorch 和 ONNX Runtime 输出。
- 可在训练命令加 `--no-ff` 并更换输出目录做消融，重新导出后将配置副本中的 `neural` 指向新文件。手柄和影子模式见[部署说明](../deploy/README.md#p3-负载估计)。

[估计器](../deploy/common/estimation/manager.py) 按[配置](../deploy/configs/estimation.yaml)检查连续 50 帧反馈。站姿误差、关节速度、陀螺仪模长和重力投影中任何一项不满足条件，窗口都会清空。未就绪时的 `policy_mass=0` 是初始值。影子模式在 `WAIT_STAND` 下显示的 `max_error_rad=0` 也是占位值，此时还没有策略目标。

当前空载阈值为 3 kg，只影响站立阶段的初始质量。进入运动后，GRU 每个策略周期继续更新质量，即使初始判断为空载也不会再锁定为零。动态估计采用系数 0.10 的低通滤波，变化率上限 10 kg/s。Hybrid 将动态修正限制在起步估计的 ±10 kg 内。回到站立状态会清空历史并重新估重。
