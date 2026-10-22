# 跨电脑训练使用指南

本仓库可以迁移到另一台电脑完成训练。训练不依赖绝对路径、外部数据集或本机缓存；场景、物理模型和训练超参数均位于仓库内。训练产物默认写入被 Git 忽略的 `runs/`，可单独复制或归档。

## 1. 前置条件

- Python 3.10–3.12；建议使用 Python 3.12。
- Git（推荐，用于克隆仓库）。
- CPU 可运行。若使用 NVIDIA GPU，须先按照 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 安装与驱动、CUDA 匹配的 Torch 版本。

不要复制旧电脑的 `.venv/`、`__pycache__/` 或 `runs/` 到新系统。复制源代码、配置和（可选）checkpoint 即可。

## 2. 在新电脑准备仓库

使用 Git：

```bash
git clone <your-repository-url> radar_rl_project
cd radar_rl_project
```

或把整个项目目录压缩、解压到新电脑。确认项目根目录中有 `requirements.txt`、`configs/default.yaml` 和 `scripts/`。

### Windows PowerShell

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\bootstrap.ps1 -Device cuda
```

若 `python` 不是所需解释器，明确指定它：

```powershell
.\scripts\bootstrap.ps1 -Python py
```

### Linux / macOS

```bash
chmod +x scripts/*.sh
./scripts/bootstrap.sh
```

两个安装脚本都会创建仓库内的 `.venv`、安装 `requirements.txt`，并执行测试。脚本失败时优先确认 `python --version` 为支持版本，以及网络能访问 PyPI。

## 3. 训练

默认配置在 `configs/default.yaml`。首次建议用少量 episode 检查流程：

```powershell
.\scripts\run_train.ps1 -Episodes 5
```

```bash
./scripts/run_train.sh --episodes 5
```

训练前建议先标定场景，确认 Pd、RMSE 与 SNR 没有饱和：

```powershell
.\.venv\Scripts\python.exe scripts\calibrate_scenario.py --samples 256
```

```bash
./.venv/bin/python scripts/calibrate_scenario.py --samples 256
```

默认配置的目标是让联合 Pd、定位 RMSE 和 SNR 在随机初始场景中具有可见变化；
如果 Pd 的绝大多数分位数都接近 1，或 RMSE 相对 `reward.rmse_reference` 小多个数量级，
应先重新标定物理/场景参数，再训练。

训练默认使用 NVIDIA GPU（`cuda`）。Windows：

```powershell
.\scripts\run_train.ps1
```

Linux/macOS：

```bash
./scripts/run_train.sh
```

没有可用 CUDA Torch 或 GPU 时，训练会明确报错；此时需显式切换到 CPU：

```powershell
.\scripts\run_train.ps1 -Device cpu
```

训练会逐 episode 输出 JSON 指标。每次启动都会在
`runs/jointppo/YYYYMMDD-HHMMSS/` 创建独立目录，不会覆盖历史训练结果；
可用 PowerShell 的 `-OutputRoot` 或 CLI 的 `--output-root` 指定其他运行根目录。
每个运行目录保存：

- `checkpoints/episode_*.pt`：每个保存间隔的完整 checkpoint；
- `latest.pt`：最后一个 checkpoint；
- `best.pt`：固定 ID validation 上最优的 checkpoint，正式评估应优先使用它；
- `metrics.json`：当前训练进程的 episode 指标；启用 `rollout_episodes > 1` 时，只有 `update_applied=true` 的行包含本次 PPO 更新指标，`update_batch_episodes` / `update_batch_steps` 记录该更新实际使用的完整 on-policy rollout；
- `validation.json`：每个 checkpoint 的固定 ID/OOD、确定性策略评估结果；
- `config.yaml`：本次训练使用的配置快照；
- `run_metadata.json`：启动时间、设备、随机种子和恢复来源。

## 3.1 可视化训练好的策略轨迹

对一个 `best.pt` 在固定环境 seed 上执行确定性 rollout，并输出 ENU 俯视轨迹、威胁区边界、任务指标和策略动作诊断：

```powershell
python scripts/visualize_jointppo_policy.py `
  --checkpoint runs/20261008-180509/20261008-180509/best.pt `
  --seed 10001 `
  --device cpu
```

默认输出到 `report/policy_visualizations/`：PNG 显示三部雷达的起终点和完整路径；同名 JSON 保存每一步的位置、reward、Pd、RMSE、欺骗概率、residual、移动 fraction、最小 threat margin 与 filter 干预记录。`--stochastic` 可改为采样策略，用于观察探索期行为；论文或 checkpoint 对比应保持默认确定性动作。

## 4. 固定验证、best checkpoint 与多 seed

默认配置会依次训练 `training.seeds` 中的 42、43、44 三个 seed。每个保存点都在
`training.validation.id_seeds` 和 `ood_seeds` 上用 deterministic 动作评估；OOD 使用
`ood_environment` 覆盖的目标初始分布。训练数据的随机场景不会进入这两份固定清单。

ID validation 的 `selection_metric` / `selection_mode` 决定 `best.pt`。默认是最大化
`mean_reward`，其中已包含硬约束和终端惩罚。`validation.json` 还分别记录
`outside_threat_zone` 违规率与终止率，不能仅凭回报判断安全性。

多 seed 完成后，输出根目录会生成 `multi_seed_summary.json`，汇总各训练 seed 在 ID/OOD
验证集上的均值与标准差。短调试可显式只跑一个 seed：

```powershell
.\scripts\run_train.ps1 -Seeds 42 -Episodes 5
```

```bash
./scripts/run_train.sh --seeds 42 --episodes 5
```

在 YAML 中修改 `training.seeds`、validation seed 清单或 OOD 覆盖项后，应作为新的实验配置保存；
不要在同一实验的中途修改它们。

训练过程为：`env.reset(joint=True)` 生成包含三类物理方向和物理特征的联合状态；JointPPO 自回归产生“3 个方向权重 + 2 个 residual logits”；环境接收三台雷达的联合动作并执行约束裁剪；每个 episode 后进行一次 PPO 更新。

## 4.1 Task-adaptive reward 实验

`configs/task_adap.yaml` 是固定权重基线（FW-JPPO）的 reward-weight task adaptation 版本（AW-JPPO）。它通过 `extends: default.yaml` 继承基线配置，唯一的训练逻辑差异是每一步的三项任务效用权重：

`weight = softmax(task_gap / temperature)`。

其中 task gap 分别是检测未达到下限、定位 RMSE 超过上限、以及欺骗概率超过上限的相对缺口。`requirements`、`temperature` 与 `max_gap` 必须在训练前冻结；不要看完 AW-JPPO 的结果后再回填这些值。Actor/Critic 输入、动作与安全过滤器、PPO 超参数、rollout 长度、训练 seed、固定 ID/OOD validation 集、`best.pt` 的选择指标均与 `default.yaml` 一致。

Windows 下启动 AW-JPPO：

```powershell
.\scripts\run_train.ps1 -Config configs\task_adap.yaml -OutputRoot runs\task_adap
```

或直接调用入口：

```powershell
.\.venv\Scripts\python.exe scripts\train_jointppo.py --config configs\task_adap.yaml --output-root runs\task_adap
```

除了既有任务与安全指标，`metrics.json` 和 `validation.json` 会记录 `mean_reward_weight_*`、`mean_reward_component_*`、`mean_task_gap_*` 与 `mean_max_task_gap`。它们用于解释权重是否确实聚焦于未满足任务；不要把 AW-JPPO 的标量 reward 与固定权重 reward 当作跨版本的唯一结论，报告时应同时给出原始 Pd、RMSE、欺骗概率和安全违规率。

### Task-context input 消融

`configs/task_adap_context.yaml` 在 AW-JPPO 的基础上，将当前的三项 task gap 和动态 reward weight 同时输入 Actor 与 Centralized Critic。特征顺序固定为 `[gap_detection, gap_localization, gap_spoofing, weight_detection, weight_localization, weight_spoofing]`；gap 使用 `max_gap` 归一化到 `[0, 1]`。每部雷达的 Actor token 都有同一份 context，Critic 同时从全局状态读取该 context。

这会改变 Actor、Critic 与 Safety Critic 的输入维度，因此与 `default.yaml`、`task_adap.yaml` 的 checkpoint 不兼容，必须从头训练。除 `task_context.enabled: true` 外，它继承 `task_adap.yaml` 的全部 reward、环境、安全、PPO、rollout、seed、validation 和 checkpoint-selection 设置：

```powershell
.\scripts\run_train.ps1 -Config configs\task_adap_context.yaml -OutputRoot runs\task_adap_context
```

### Dynamic weight 仅输入 Critic 消融

`configs/task_adap_critic_weight.yaml` 是与 AW-JPPO 的最小差异实验：Actor 输入完全不变；保留 Critic 原有的局部状态、物理方向和全局状态，并仅在其 global state 末尾追加三个当前动态 reward weight：`[weight_detection, weight_localization, weight_spoofing]`。不输入 task gap，不修改 reward、Actor、环境、安全、PPO、rollout、训练 seed、固定 validation 或 best-checkpoint 选择。

```powershell
.\scripts\run_train.ps1 -Config configs\task_adap_critic_weight.yaml -OutputRoot runs\task_adap_critic_weight
```

该版本的 Critic（以及复用同一 global state 的 Safety Critic）输入维度改变，因此必须从头训练；Actor checkpoint 形状不变，但为保持完整实验可复现性也不应混用旧 checkpoint。

### Task-conditioned cross-attention

`configs/task_adap_cross_attention.yaml` 继承 Critic-only dynamic-weight 版本，并在 Actor 中增加 task-conditioned cross-attention。每个决策时刻将三个动态 reward weight 构成独立 task token：`[weight_detection]`、`[weight_localization]`、`[weight_spoofing]`，再加各自可学习的任务身份 embedding。第 n 个自回归 radar token 的 Transformer 隐表示作为 Query，三个 task token 作为 Key/Value，因此生成第 n 部雷达动作时可选择性关注当前任务优先级。

动态 weight 不会拼接到 Actor observation；它作为独立张量随 on-policy rollout 存储，并在 PPO replay 时原样送回 cross-attention，避免执行与训练时的条件不一致。除该 Actor attention layer 外，配置继承 `task_adap_critic_weight.yaml` 的 reward、Critic weight 输入、环境、安全、PPO、rollout、seed、validation 与 checkpoint-selection 设置。

```powershell
.\scripts\run_train.ps1 -Config configs\task_adap_cross_attention.yaml -OutputRoot runs\task_adap_cross_attention
```

该 Actor 结构与此前所有 checkpoint 不兼容，必须从头训练。

### FW + task-conditioned cross-attention

`configs/fw_cross_attention.yaml` 是固定权重基线的 Actor 结构消融（FW+CA）。它继承 `default.yaml`：reward 仍为固定权重 `[0.4, 0.3, 0.3]`，Critic 输入、环境、安全机制、PPO、rollout、训练 seed、validation 与 checkpoint 选择均不变；仅启用 Actor task-conditioned cross-attention。

因此，三个 task token 的数值部分在整个实验中恒为固定 reward weights，而任务身份 embedding 和 cross-attention 的 Q/K/V 投影仍会训练。该实验用于隔离“额外 attention 容量/任务身份先验”对 FW-JPPO 的影响，**不**测试动态任务优先级适配；若需要后者，应使用 AW-JPPO cross-attention。

```powershell
.\scripts\run_train.ps1 -Config configs\fw_cross_attention.yaml -OutputRoot runs\fw_cross_attention
```

task weights 仍不拼接到 Actor observation，而是作为独立 task-token 输入随 rollout 存储并在 PPO update 时复用。该 Actor 结构与 FW-JPPO checkpoint 不兼容，必须从头训练。

## 5. 断点恢复与迁移 checkpoint

复制具体运行目录中的 checkpoint，例如
`runs/jointppo/20260923-223000/latest.pt`，到新电脑后恢复：

```powershell
.\scripts\run_train.ps1 -Resume runs\jointppo\20260923-223000\latest.pt -Episodes 200
```

```bash
./scripts/run_train.sh --resume runs/jointppo/20260923-223000/latest.pt --episodes 200
```

`--episodes` 表示总 episode 上限，不是“额外训练次数”。例如 checkpoint 记录 episode 24，传入 `--episodes 200` 将从 25 继续训练到 199。

恢复训练时必须使用相同的雷达数量、Actor/Critic 网络尺寸和状态特征维度；最稳妥的做法是连同使用过的 YAML 配置一起保存。可先复制 `configs/default.yaml` 并在副本中修改实验参数。

## 6. 常用配置项

`configs/default.yaml` 中：

- `task` / `environment`：雷达数量、步长、初始 ENU 位置、安全距离与速度；二维 TDOA 至少需要 3 台雷达。
- `radar`：检测、定位、欺骗物理模型参数。
- `training.episodes`：总训练 episode。
- `training.seeds`：完整实验的训练 seed 列表；命令行 `--seeds` 可临时覆盖它。
- `training.validation`：固定 ID/OOD seed、OOD 场景覆盖项及 best checkpoint 的选择指标。
- `training.joint_ppo.residual_scale`：物理推荐方向外的残差幅度，默认 0.1。
- `training.joint_ppo.min_residual_std` / `max_residual_std`：residual latent 标准差的可导范围；不要改回硬截断。
- `training.joint_ppo.residual_entropy_coef`：residual 的早期探索奖励；它独立于权重的 `entropy_coef`，并退火到 0。
- `training.joint_ppo.residual_std_target` / `residual_std_penalty`：引导探索强度回落到目标范围。
- `training.joint_ppo.rollout_episodes`：每次 PPO 更新累计的完整 episode 数。默认 5，以降低单条 trajectory 的优势与策略梯度方差；episode 边界仍会在 GAE 和安全风险标签中严格截断。
- `training.joint_ppo.safety`：Safety Critic、逐样本风险 hinge、最小干预 threat-zone filter 与未来风险标签的配置。过滤器始终保留为硬保护；发生干预的 transition 不参与任何 PPO 策略项（ratio、熵、residual 方差正则与 KL），只参与 Value、Safety Critic、风险 hinge 和 intervention loss。策略额外输出一个步长 fraction，因此 filter 的缩短步长可被 intervention loss 精确监督；该动作维度变更使旧 checkpoint 不兼容。
- `training.joint_ppo.hidden_dim`、`num_layers`、`num_heads`：Transformer 结构；`hidden_dim` 必须可被 `num_heads` 整除。
- `training.joint_ppo.save_interval`：保存 checkpoint 的间隔。

## 7. 可复现性与排错

每个训练 seed 会固定 Python、NumPy 与 Torch 的随机状态；不同 CPU/GPU、Torch 版本或 GPU 非确定性内核仍可能产生数值差异。发表或对比实验时，记录 Git commit、完整 YAML、Python/Torch 版本、设备信息、`best.pt` 与对应 validation 记录。

常见问题：

- `CUDA was requested but is unavailable`：改用 `cpu`，或按 PyTorch 官方说明重新安装匹配 CUDA 的 Torch。
- Windows Anaconda 出现 `libiomp5md.dll already initialized`：训练入口已在进程启动时处理此类冲突；仍建议优先用 bootstrap 创建的独立 `.venv`，不要混用 Conda 环境中的 Torch 与 pip 安装的 Torch。
- `hidden_dim must be divisible by num_heads`：修改 YAML，让两者整除。
- `physics-guided JointPPO requires at least three detectors`：二维 TDOA 部署至少配置 3 台雷达。
- 依赖安装失败：删除新电脑上刚创建的 `.venv`，确认 Python 版本后重新运行 bootstrap；不要删除源代码目录或训练 checkpoint。
