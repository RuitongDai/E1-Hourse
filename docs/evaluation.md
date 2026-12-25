# E1 评估、导出验证与历史结果

[返回操作手册](../README.md) · [算法与指标](algorithm.md) · [部署说明](../deploy/README.md)

在仓库根目录执行。先按[选择 P2 检查点](../README.md#4-p2-负载残差策略)设置 `RUN`、`ITER`、`P2_RUN`、`CKPT`、`POLICY` 和 `EST`。各节的命令使用新版 Walk，历史结果单独标明旧模型。所有负载均为仿真刚性配重。

## 1. P2 固定负载对照

[评估程序](../scripts/evaluation/evaluate_payload.py) 读取 P2 训练检查点 `model_*.pt`，自动加载与训练配套的冻结 P1。两组都用同一个 Payload 环境、显式 PD、相同的速度指令和成对的初始状态。`nominal` 关闭补偿，`residual` 使用 P2 的确定性输出与 0.5 力矩缩放。评估不更新权重，也不向训练目录写入文件。

### 1.1 先跑小规模对照

在项目根目录运行。以下示例选取 0、40、80 kg，每个负载各测试两种模式、8 个环境，合计 48 个首回合。`--local-plane` 使用随工具提供的[水平碰撞平面](../scripts/evaluation/plane.usda)，沿用任务地面物理材质，适合缺少在线资源时的离线预检。

```bash
uv run --locked --extra importers python scripts/evaluation/evaluate_payload.py \
  --checkpoint "$CKPT" --device cpu --local-plane \
  --payloads 0 40 80 --num_envs 8 --seeds 7 --duration 20 --vx 0.4 \
  --output "outputs/evaluation/$RUN/check_$ITER" --plot
```

先看 `summary.csv` 的 `completed`、`survival_rate` 和 `success_rate`。0 kg 时两组的 `residual_abs_nm` 均应为 0。若重载下存活率高而任务成功率低，先查看平面速度及偏航角速度误差，再检查关节限幅和机身姿态。

### 1.2 正式直行实验

正式实验默认加载 Isaac Lab 原始地面，需要[环境配置](../README.md#1-环境配置)中的资源。以下命令跑 9 个负载、2 种模式、5 个种子，每组 128 个并行环境，共 11520 个首回合。默认输出目录由训练时间戳和模型文件名确定。

```bash
uv run --locked --extra importers python scripts/evaluation/evaluate_payload.py \
  --checkpoint "$CKPT" --device cuda:0 \
  --payloads 0 10 20 30 40 50 60 70 80 --modes nominal residual \
  --num_envs 128 --seeds 1 2 3 4 5 --duration 20 --vx 0.4 --plot
```

每一组相同指令、负载和种子的对照全部完成后，工具将数据保存到输出目录的 `.batches/`。中断后在原命令末尾追加 `--resume`，程序会校验配置及模型哈希，复用完整组并重跑缺失组。重新实验时可指定新的 `--output`，默认拒绝写入非空目录。不要让两个进程同时写同一个目录。

### 1.3 多方向实验与绘图

`--suite` 依次测试站立、0.3 / 0.4 / 0.8 m/s 前进、0.4 m/s 后退、左右各 0.3 m/s 侧移、左右各 0.5 rad/s 转向。每条命令单独汇总和绘图。单独测试时用 `--vx`、`--vy`、`--yaw`，例如原地转向用 `--vx 0 --yaw 0.5`。任务会将不超过 0.2 m/s 的平移指令清零，评估程序会拒绝该范围内的非零指令。

```bash
uv run --locked --extra importers python scripts/evaluation/evaluate_payload.py \
  --checkpoint "$CKPT" \
  --suite --payloads 0 20 40 60 80 --num_envs 128 --seeds 1 2 3 4 5 \
  --output "outputs/evaluation/$RUN/motions_$ITER" --plot
```

已完成的实验可独立重绘，无需启动仿真。下面的路径对应第 1.2 节。

```bash
uv run --locked --extra importers python scripts/evaluation/plot_results.py \
  --results "outputs/evaluation/$RUN/model_$ITER"
```

### 1.4 统计口径与文件

- 关闭探索噪声、观测噪声、课程、随机推力、关节增益、接触材质和其他机体质量随机化。保留任务的初始机身位姿随机化。每组核对实际负载、指令和两种模式的初始状态。
- [采集器](../scripts/evaluation/recorder.py) 从起步开始记录，包含终止帧，每个环境只统计第一次重置前的回合。关节位置、速度和力矩按 200 Hz 采集，机身状态和足端接触按 50 Hz 采集。时长必须是 0.02 s 的正整数倍。
- **存活率**统计完整运行指定时长且无异常终止或越界的回合。**任务成功率**还要求全程机身坐标系平面速度向量 RMSE 小于 0.1 m/s、偏航角速度 RMSE 小于 0.15 rad/s。可用 `--velocity-tol` 和 `--yaw-tol` 调整。两者都以全部试验为分母，CSV 比例值为 0～1。
- [指标计算](../scripts/evaluation/metrics.py) 用 0.658 m 作为机身目标高度。关节利用率为执行力矩绝对值除以仿真上限，超限率统计限幅前请求力矩绝对值超过上限的比例。机械功率取各关节力矩与角速度乘积的绝对值之和。足滑指标使用接触时踝部连杆原点的平面速度作近似。
- 汇总中的姿态、跟踪、功率等指标按跑满时长的有效回合取均值。没有完整回合时留空。失败组仍保留存活时间和终止前的关节统计，比较不同组时需同时查看样本量。刚性配重仿真结果无法证明实机额定承重或载人安全性。

| 输出 | 内容 |
| --- | --- |
| `config.yaml` | 模型路径与 SHA-256、地面选项、步长、种子、速度指令、初始位姿范围和阈值 |
| `summary.csv` | 每个指令、负载和模式一行，跨种子汇总，平均存活时长包含失败回合 |
| `episodes.csv` | 每个种子与环境的首回合时长、存活和成功标记、速度、姿态、振动、足滑与关节指标 |
| `joint_metrics.csv` | 每组每个关节一行，包含失败前缀，各环境等权平均，峰值利用率取组内最大值 |
| `trajectories/*.npz` | 每组默认保存环境 0 的首回合。物理步时间轴 `physics_s` 对应 `q/dq/target/pd/residual/requested/applied`，控制步时间轴 `control_s` 对应机身位姿、速度、足端位置和接触状态 |
| `figures/` | [绘图程序](../scripts/evaluation/plot_results.py) 生成存活与成功率、速度跟踪、高度、姿态、关节跟踪、补偿与功率、26 关节峰值利用率热力图，以及最大负载下第一个种子环境 0 的右前踝关节分析和力矩分解图 |

`--traces N` 控制每组保留的轨迹数。设为 0 可减少磁盘占用，此时只生成前 7 张统计图。完整评估目录位于 Git 忽略的 `outputs/` 下。

## 2. 合并导出与性能

[导出工具](../scripts/export/export_combined.py) 将冻结的 P1 和选定的 P2 封装为单个 FP32 ONNX，固定批量为 1。模型内嵌全部权重，不需要 `.onnx.data`。导出不启动仿真，也不修改训练目录或评估结果。

### 2.1 导出与验证

在项目根目录运行。保留训练目录中的 `params/env.yaml` 和 `params/agent.yaml`，工具从中读取训练时的关节顺序、控制参数、观测处理和网络结构。默认 P1 是项目内的 `policies/walk/policy_9999.pt`，可通过 `--nominal` 指向同一模型的副本，SHA-256 必须与训练记录一致。

```bash
.venv/bin/python scripts/export/export_combined.py \
  --checkpoint "$CKPT" --verify --benchmark --runtime-python .venv-deploy/bin/python
```

测时示例使用 [部署环境](../deploy/README.md#新环境和回归测试)。尚未安装时可只保留 `--checkpoint "$CKPT" --verify`。默认输出为 `outputs/policies/<训练时间戳>/model_<轮数>/`。已有同名结果时，直接使用第 2.2 节复验，或在导出命令后追加 `--output outputs/policies/another_export` 指定新目录。全部请求的检查成功后才发布文件。

| 文件 | 用途 |
| --- | --- |
| `combined_policy_<轮数>.onnx` | 单文件双 Actor 推理，opset 18 |
| `policy_config.yaml` | 输入输出索引、尺度、裁剪、历史动作、关节参数、来源与文件哈希 |
| `combined_policy_<轮数>.pt` | 同一计算逻辑的 TorchScript 版本 |
| `verification.json` | `--verify` 生成的单帧与连续反馈误差、质量门控和验证后端 |
| `benchmark.json` | `--benchmark` 生成的单模型与双会话 CPU 延迟、文件大小、运行后端 |

仿真接入时使用 ONNX 和配套 YAML。仅加载P2 Play 生成的 `policy_<轮数>.onnx` 会得到单独的 P2，输入输出维度不同。导出目录由 Git 忽略，迁移工作区时请另行复制。

### 2.2 单独复验和测时

[一致性验证](../scripts/export/verify_combined.py) 会核对源模型和输出文件哈希、YAML 以及网络输出。在 0、20、40、60、80 kg 共比较 160 组单帧输入，并用 1000 帧合成传感器序列让各模型独立更新动作历史。默认误差判据为 `atol=1e-5`、`rtol=1e-4`。若发现同轮独立 P2 TorchScript，会先比对权重再用它作参考。移动过源模型时可追加 `--checkpoint` 和 `--nominal` 指向新路径。

```bash
.venv/bin/python scripts/export/verify_combined.py --directory "$POLICY"
```

[测时工具](../scripts/export/benchmark.py) 先比较单会话和双会话的数值，再预热 100 次并交替计时 1000 次。双会话计入中间观测拼接，均不计加载、传感器采集或 PD 时间。验证和测时优先使用 ONNX Runtime。未安装时会用 `onnx.reference`，请查看报告中的 `backend`，参考解释器耗时不代表部署性能。导出时可追加 `--runtime-python /path/to/python`，单独指定已装 NumPy、ONNX Runtime 的测时解释器。

若 P2 已回放并导出同轮残差 ONNX，可独立重测。

```bash
.venv-deploy/bin/python scripts/export/benchmark.py \
  --model "$POLICY/combined_policy_$ITER.onnx" \
  --nominal source/e1_hourse/assets/E1_Quadruped/policies/walk/policy_9999.onnx \
  --payload "$P2_RUN/exported/policy_$ITER.onnx"
```

## 3. P3 质量敏感性与闭环对照

完成 [P3 导出](../README.md#5-双-actor-合并导出)后执行。每次评估请使用新的输出目录。

```bash
.venv-deploy/bin/python -m scripts.estimation.evaluate_sensitivity --policy "$POLICY" --output "$EST/sensitivity"
.venv-deploy/bin/python -m scripts.estimation.evaluate_closed_loop --policy "$POLICY" \
  --estimation-config "$EST/estimation.yaml" --output "$EST/closed_loop"
.venv-deploy/bin/python -m scripts.estimation.evaluate_closed_loop --policy "$POLICY" \
  --estimation-config "$EST/estimation.yaml" --seeds 0 13 24 --command 0 0 0.5 --output "$EST/turn"
.venv/bin/python -m scripts.estimation.plot_results "$EST"/{sensitivity,closed_loop,turn}
```

默认物理配重为 0～80 kg，每 10 kg 一档。每次先站立 2 s、待机 1.4 s，再执行 10 s 的 0.4 m/s 直行，包含指令限速和动作渐入。种子 0 使用标称参数，正数种子按相同随机数给各方法施加关节零偏和刚度变化。可用 `--payloads 0 40 80` 缩小实验。敏感性脚本支持 `--errors -10 -5 0 5 10`，跳过超出 0～80 kg 的输入。

各目录下的 `results.csv` 保留每次试验的状态、质量误差、机身速度跟踪、姿态角速度、机身高度和世界坐标位移。机身高度降到 0.40 m 或直立方向投影降到 0.5 时标记跌倒。绘图脚本生成 `comparison.png` 和 `summary.json`，均值只统计跑满的回合。

## 4. 旧版模型历史结果

这些记录来自无时钟策略，保留用于对照。复现新版 Walk 时请重新评估。

### 冻结 P1，关闭补偿

在 CPU Newton MJWarp 上用种子 7 和两个并行环境做了 300 步直行测试。前进指令为 0.4 m/s，侧移与转向指令为零。关闭观测噪声、推力、增益、材质、其他机体质量和初始基座姿态随机化。均值排除前 25 步，提前重置的组不统计均值。

| 策略与负载 | 平均前进速度 | 平均机身高度 | 6 秒内的表现 |
| --- | --- | --- | --- |
| Flat 隐式 PD，空载 | 0.404 m/s | 0.6628 m | 无重置 |
| Payload 显式 PD，0 kg | 0.407 m/s | 0.6629 m | 无重置 |
| Payload 显式 PD，20 kg | 0.410 m/s | 0.6535 m | 无重置 |
| Payload 显式 PD，80 kg | — | — | 两个环境均在约 1.22 秒触发首次异常接触 |

这些数据仅描述冻结 P1 且补偿为零时的一次短测。80 kg 只表示仿真课程上限。短训和回放无法确定实机额定承载能力或载人安全性。

### 旧版 P2 离线预检

下表是旧版无时钟 `2026-12-16_09-44-29/model_8000` 在离线平面的 CPU 预检结果。指令为前进 0.4 m/s，每组 8 个首回合，仅使用种子 7。分子分别表示跑满 20 秒的回合数和同时通过速度跟踪门槛的回合数。

| 负载 | 补偿 | 跑满时长 | 任务成功 | 平面速度 RMSE（m/s） | 平均机身高度（m） |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 kg | 关 / 开 | 各 8/8 | 各 8/8 | 0.0477 | 0.6630 |
| 40 kg | 关 | 8/8 | 0/8 | 0.2394 | 0.6351 |
| 40 kg | 开 | 8/8 | 8/8 | 0.0649 | 0.6629 |
| 80 kg | 关 | 0/8 | 0/8 | — | — |
| 80 kg | 开 | 8/8 | 8/8 | 0.0738 | 0.6644 |

80 kg 无补偿组平均在 1.38 s 终止。开启补偿后，四个踝俯仰关节都出现过请求力矩超限，左前踝最高，平均占该关节采样点的 0.40%。上述数据只适用于本次预检。

### 旧版 MuJoCo 直行

本机对旧版无时钟 `model_8000` 做了 0～80 kg、每 10 kg 一组的单次直行检查。每组 12 s，前 2 s 站立，接下来 2 s 策略渐入。9 组均跑满。80 kg 组后 8 s 的机身平均前向速度为 0.408 m/s，平均侧向速度为 0.050 m/s。末次采样时世界坐标横向偏移约 0.99 m，偏航约 20.85°。当前指令直接给偏航角速度，未启用航向保持。该检查用于验证部署流程，负载对照统计见本节预检表。

### 旧版 P3

原静态回归测试 MAE 为 2.23 kg，GRU 运动窗口为 1.20 kg，屏蔽前馈后为 3.37 kg。下表为旧版各组回合的平均质量绝对误差，完成数包括真实质量对照 `oracle`。

| 场景 | 静态 A | GRU B | 混合 | 完成数 |
| --- | ---: | ---: | ---: | ---: |
| 标称直行 | 0.31 kg | 0.49 kg | 0.45 kg | 36/36 |
| 直行，种子 1、2、3 | 0.58 kg | 0.55 kg | 0.54 kg | 108/108 |
| 直行，刚度约 +4.7% 和 −4.2%，种子 13、24 | 2.59 kg | 0.86 kg | 0.85 kg | 72/72 |
| 原地转向 0.5 rad/s，种子 0、13、24 | 1.83 kg | 2.28 kg | 2.12 kg | 108/108 |

独立的 9×9 固定输入错配实验跑满 67/81 组，14 组跌倒均出现在低估至少 40 kg 的组合。这个观察只适用于本次工况。标称直行中，60 kg 的真实质量对照在 10 s 后也有约 1.03 m 横向偏移。估重准确度、直线运动质量和实际承载能力需要分别验证。所有数据来自固定刚性配重的仿真，尚未验证真人运动或真机估重。
