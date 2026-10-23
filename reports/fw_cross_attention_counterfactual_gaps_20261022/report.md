# FW+cross-attention 的事后 task-gap 诊断

FW+CA 训练使用固定 reward `[0.4, 0.3, 0.3]`，没有定义 task requirement。因此其训练日志里的 `mean_task_gap_* = 0` 是设计使然，不能据此判断任务是否达标。

本报告仅将历史 episode-level 原始指标代入 AW 的冻结 requirements：$P_D\geq 0.95$、RMSE $\leq 10.0$ m、$P_{spoof}\leq 0.3$，并使用 `max_gap=5` 计算诊断 gap。它没有参与已经完成的训练、reward、Actor、Critic 或 checkpoint selection。

由于历史 `metrics.json` 只保存 episode mean，表中 gap 是由 episode mean 计算的近似诊断；它不等于训练时逐 step gap 的平均值。

## Late phase（episodes 801–1000）

| Seed | Run | $g_{det}$ | $g_{loc}$ | $g_{spoof}$ |
|---:|---|---:|---:|---:|
| 42 | `20261022-134140` | `0.171` | `0.808` | `1.482` |
| 43 | `20261022-143144` | `0.343` | `3.069` | `2.043` |
| 44 | `20261022-152059` | `0.228` | `1.247` | `1.701` |

![Counterfactual gaps](figures/counterfactual_task_gaps.png)
