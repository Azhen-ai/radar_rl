# FW fusion PPO 梯度诊断

`configs/fw_fusion_autoregressive.yaml` 启用 `training.joint_ppo.ppo_gradient_diagnostics`。
该开关只增加观测和日志，不改变 PPO 的损失函数、更新次数、奖励或动作。
诊断会增加反向传播和前向推理开销；其它配置默认关闭。

从项目根目录运行：

```powershell
python scripts/train_jointppo.py --config configs/fw_fusion_autoregressive.yaml --device cuda --seeds 42 43 44 --output-root runs/fw_fusion_ppo_diagnostics
```

每次 PPO 更新对应的 episode 行保存在该 run 的 `metrics.json`。未触发更新的行没有这些字段。
默认每五个完整 episode 更新一次；一个更新最多进行四次优化器步骤。

## 重点字段

| 字段 | 含义 |
| --- | --- |
| `raw_advantage_mean/std/p05/median/p95` | GAE 在批次标准化之前的分布；不等于梯度强度。 |
| `ppo_grad_l2_*` | 仅由 PPO 策略损失产生的参数梯度范数，取本次更新各优化器步骤的平均值。 |
| `total_grad_l2_*` | 熵、安全损失等合并后、全局梯度裁剪之前的对应范数。 |
| `parameter_update_l2_*`、`parameter_update_relative_*` | 本次更新完成后相对更新前的参数变化；包含所有损失和 Adam 的作用。 |
| `probe_*_abs_change` | 从本次 rollout 的前 32 个状态中，比较更新前后确定性权重、方向 residual、移动比例的平均绝对变化。探针在一次更新内固定，不保证跨更新相同。 |
| `ppo_clipped_fraction` | 有效 PPO 样本中，因概率比越过有利方向的裁剪边界而不再贡献策略梯度的比例。与环境的 `action_clipped_rate` 不同。 |
| `global_preclip_grad_l2`、`global_grad_clip_scale` | actor 与 critic 联合梯度的裁剪前范数，以及实际施加的全局缩放系数。 |
| `updates`、`early_stopped`、`approx_kl` | 本次实际优化器步骤数、是否因近似 KL 超阈值提前结束、步骤平均近似 KL。 |

`*` 包括 `observation_encoder`、`direction_encoder`、`fusion`、`action_encoder`、
`transformer`、`weight_head`、`directional_mean_head`、`movement_mean_head`、
`directional_std_head` 和 `movement_std_head`。方向 residual 与移动步长共用输出层，
日志按输出行拆分它们的梯度和参数变化。

## 如何判断“有没有有效的 advantage 信号”

先看 `ppo_grad_l2_weight_head` 和 `ppo_grad_l2_movement_mean_head` 是否持续非零；
它们隔离了 advantage 对输出头的直接梯度。再看对应的总梯度、参数更新和探针输出变化。
如果 PPO 梯度非零，但 `global_grad_clip_scale` 长期很小，送入 Adam 的梯度会被全局裁剪缩放；
Adam 还会按历史梯度调整步幅，因此要结合实际参数和探针输出变化判断影响。
如果 PPO 梯度、参数更新和探针输出变化都长期很小，可认为该分支没有有效更新。
这些量不能判断更新方向是否改善回报，需要另外做配对反事实实验。
