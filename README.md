
# 一个用于“多探测器协同探测与定位规划”的强化学习项目骨架

当前版本包含物理引导的二维 JointPPO 基线：检测、定位、抗欺骗方向作为建议，策略可通过小幅 residual action 修正方向。

跨电脑安装、训练、GPU、断点恢复说明见 [docs/PORTABLE_TRAINING.md](docs/PORTABLE_TRAINING.md)。

## 目录职责

- `main.py`：程序入口，仅负责组装配置、环境、智能体和训练流程
- `configs/`：任务配置与训练配置
- `radar_rl/models.py`：探测器、目标、状态、动作、配置等数据模型
- `radar_rl/environment.py`：强化学习环境
- `radar_rl/geometry.py`：坐标、距离、方向等几何计算
- `radar_rl/constraints.py`：可达域、威胁区、探测器间距等约束
- `radar_rl/radar/`：雷达探测与定位物理模型
- `radar_rl/agents.py`：RandomAgent、RL Agent 接口
- `radar_rl/rollout.py`：完整 episode 的交互和轨迹采集
- `radar_rl/algorithms/`：PPO/SAC 等训练算法
- `radar_rl/training.py`：训练、评估、保存
- `radar_rl/presentation.py`：轨迹、奖励、Pd、RMSE 等可视化
- `radar_rl/io.py`：JSON 输入输出适配

## 第一阶段建议

1. 先实现 `models.py`
2. 再实现 `geometry.py`
3. 实现 `constraints.py`
4. 搭通 `environment.py`
5. 使用 `RandomAgent` 跑通 episode
6. 再补雷达探测概率和定位精度模型
7. 最后接入 PPO / SAC
