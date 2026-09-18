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

默认使用 CPU。Windows 上使用 GPU：

```powershell
.\scripts\run_train.ps1 -Device cuda
```

Linux/macOS：

```bash
./scripts/run_train.sh --device cuda
```

训练会逐 episode 输出 JSON 指标，并在 `runs/jointppo/` 保存：

- `latest.pt`：Actor、Critic、优化器和完成 episode；
- `metrics.json`：当前训练进程的 episode 指标。

训练过程为：`env.reset(joint=True)` 生成包含三类物理方向和物理特征的联合状态；JointPPO 自回归产生“3 个方向权重 + 2 个 residual logits”；环境接收三台雷达的联合动作并执行约束裁剪；每个 episode 后进行一次 PPO 更新。

## 4. 断点恢复与迁移 checkpoint

复制 `runs/jointppo/latest.pt` 到新电脑的同一路径（或任意可访问路径），然后：

```powershell
.\scripts\run_train.ps1 -Resume runs\jointppo\latest.pt -Episodes 200
```

```bash
./scripts/run_train.sh --resume runs/jointppo/latest.pt --episodes 200
```

`--episodes` 表示总 episode 上限，不是“额外训练次数”。例如 checkpoint 记录 episode 24，传入 `--episodes 200` 将从 25 继续训练到 199。

恢复训练时必须使用相同的雷达数量、Actor/Critic 网络尺寸和状态特征维度；最稳妥的做法是连同使用过的 YAML 配置一起保存。可先复制 `configs/default.yaml` 并在副本中修改实验参数。

## 5. 常用配置项

`configs/default.yaml` 中：

- `task` / `environment`：雷达数量、步长、初始 ENU 位置、安全距离与速度；二维 TDOA 至少需要 3 台雷达。
- `radar`：检测、定位、欺骗物理模型参数。
- `training.episodes`：总训练 episode。
- `training.joint_ppo.residual_scale`：物理推荐方向外的残差幅度，默认 0.1。
- `training.joint_ppo.hidden_dim`、`num_layers`、`num_heads`：Transformer 结构；`hidden_dim` 必须可被 `num_heads` 整除。
- `training.joint_ppo.save_interval`：保存 checkpoint 的间隔。

## 6. 可复现性与排错

配置中的 `training.seed` 固定 Python、NumPy 与 Torch 的随机种子；不同 CPU/GPU、Torch 版本或 GPU 非确定性内核仍可能产生数值差异。发表或对比实验时，记录 Git commit、完整 YAML、Python/Torch 版本、设备信息和 checkpoint。

常见问题：

- `CUDA was requested but is unavailable`：改用 `cpu`，或按 PyTorch 官方说明重新安装匹配 CUDA 的 Torch。
- Windows Anaconda 出现 `libiomp5md.dll already initialized`：训练入口已在进程启动时处理此类冲突；仍建议优先用 bootstrap 创建的独立 `.venv`，不要混用 Conda 环境中的 Torch 与 pip 安装的 Torch。
- `hidden_dim must be divisible by num_heads`：修改 YAML，让两者整除。
- `physics-guided JointPPO requires at least three detectors`：二维 TDOA 部署至少配置 3 台雷达。
- 依赖安装失败：删除新电脑上刚创建的 `.venv`，确认 Python 版本后重新运行 bootstrap；不要删除源代码目录或训练 checkpoint。
