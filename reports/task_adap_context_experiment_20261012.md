# AW-JPPO task-context input 实验报告

日期：2026-10-12  
实验目录：`runs/task_adap_context/task_adap_context/`  
配置：`configs/task_adap_context.yaml`

## 实验定义

本实验继承 AW-JPPO 的动态 reward weight 设置，并额外将当前 task context 输入网络：

`[gap_detection, gap_localization, gap_spoofing, weight_detection, weight_localization, weight_spoofing]`。

三项 gap 按 `max_gap` 归一化至 `[0, 1]`；每个 Actor token 接收同一份 context，Centralized Critic 和 Safety Critic 也从 global state 接收该 context。除该输入扩展外，reward、环境、安全机制、PPO、rollout、训练 seeds 与固定 ID/OOD validation 协议均继承 `task_adap.yaml`。

所有三条运行的 `config.yaml` 均确认包含：

```yaml
task_context:
  enabled: true
```

## Selected-checkpoint 结果

每个 `best.pt` 仍按固定 ID validation 的动态 reward `mean_reward` 最大化选择。均值与标准差是三条训练 seed 的总体标准差。

| 指标 | AW-JPPO 1009 | AW-JPPO + task context 1011 |
|---|---:|---:|
| ID Pd | 0.937 ± 0.007 | 0.894 ± 0.024 |
| ID RMSE | 8.22 ± 0.71 m | 15.70 ± 0.74 m |
| ID P_spoof | 0.452 ± 0.037 | 0.642 ± 0.132 |
| OOD Pd | 0.259 ± 0.023 | 0.172 ± 0.045 |
| OOD RMSE | 48.63 ± 5.00 m | 79.77 ± 18.46 m |
| OOD P_spoof | 0.926 ± 0.009 | 0.949 ± 0.013 |

| Training seed | Run | best episode | ID reward | ID Pd | ID RMSE | ID P_spoof | OOD reward |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | `20261011-200845` | 50 | 45.80 | 0.88 | 15.42 m | 0.70 | 51.17 |
| 43 | `20261011-205244` | 125 | 40.08 | 0.87 | 16.71 m | 0.77 | 48.68 |
| 44 | `20261011-213650` | 725 | 62.22 | 0.93 | 14.96 m | 0.46 | 42.15 |

## 训练动态

- seed 42 在 episode 50 达到最优后，ID reward 从 45.80 下降并长期停在约 39；Pd 约 0.87、RMSE 约 18 m、P_spoof 约 0.78。
- seed 43 在 episode 125 达到最优后，ID reward 从 40.08 下降并长期停在约 35；Pd 约 0.86、RMSE 约 21.5 m、P_spoof 约 0.83。
- seed 44 是唯一部分学习成功的 seed，在 episode 725 达到 ID reward 62.22；其后退化至 episode 1000 的 56.90。

因此这不是轻微的后期 policy degradation：两个 seed 很早便落入低质量策略，且三个 seed 的收敛行为分歧很大。

## 动作诊断

对每个 `best.pt` 在固定 ID seed `10001` 以确定性动作 rollout，得到：

| Training seed | 平均 Actor 权重 `[det, loc, spoof]` | 平均 movement fraction | 解释 |
|---:|---|---:|---|
| 42 | `[0.303, 0.328, 0.369]` | 0.273 | 权重近均分，机动不足 |
| 43 | `[0.315, 0.369, 0.316]` | 0.242 | 权重近均分，机动不足 |
| 44 | `[0.387, 0.241, 0.372]` | 0.681 | 机动显著更充分，表现相对较好 |

在 seed 42/43 的 validation 中，动态 reward 自身给 spoofing 的平均权重约为 0.70；但 Actor 的执行权重没有相应偏向 spoofing，且 movement fraction 很低。也就是说，网络虽然接收了“spoofing gap 大”的 context，但没有稳定将其转化为有效机动。

训练 histories 和固定 ID/OOD validation 均未观察到 threat-zone 违规；三 seed 的 filter intervention 也均为零。因此该实验不能说明 risk-aware safety learning 有效，安全过滤器在该分布上仍主要是备用保护。

## 结论

task context 输入是一个负向消融：相较 1009 AW-JPPO，ID 与 OOD 的三项任务结果均退化，并放大了训练 seed 敏感性。

一个关键解释是信息冗余：原 Actor 物理特征已经含有当前 Pd、归一化 RMSE 与 `P_spoof`；task gap 和 dynamic weight 是这些指标与固定 requirements 的确定性变换。额外输入没有提高状态可观测性，只改变了网络输入维度和优化条件，可能使 PPO 更容易收敛到低移动、近均匀任务权重的策略。

因此该版本不作为性能改进方案保留，可作为“显式 task context 输入未改善动态奖励训练”的消融结果。下一步若继续利用 dynamic weight，更合理的方向是仅向 Critic 提供该全局任务优先级，或将其作为对 Actor 任务方向混合的可回退软引导，而非重复广播为每个 Actor token 的状态特征。
