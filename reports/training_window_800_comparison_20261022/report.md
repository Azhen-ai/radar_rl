# 五个版本在 episode 800 附近的训练指标比较

日期：2026-10-22  
数据窗口：每个 seed 的 training episodes **751–850**（共 100 个 stochastic rollout episode）。

## 方法与可比性

表中先对每个训练 seed 的 `metrics.json` 求窗口均值，再报告三个 seed 的均值 ± 样本标准差。三个指标均来自**训练时的采样动作**，不是 deterministic validation；它们用于观察训练过程的中后期状态，不能替代各版本 `best.pt` 的固定 ID/OOD 评估。

不要横向比较 reward：FW 与 AW 的 reward scalarization 不同。仅比较原始物理任务指标：$P_D$ 越高越好、RMSE 越低越好、$P_{spoof}$ 越低越好。

## 结果

| Version | $P_D$ ↑ | RMSE ↓ | $P_{spoof}$ ↓ |
|---|---:|---:|---:|
| FW-JPPO (1008) | 0.841 ± 0.013 | 16.37 ± 2.04 m | 0.700 ± 0.043 |
| Initial AW-JPPO (1009) | 0.844 ± 0.022 | 16.08 ± 2.55 m | 0.700 ± 0.041 |
| AW + task context (1011) | 0.760 ± 0.065 | 26.98 ± 8.77 m | 0.829 ± 0.094 |
| AW + Critic weight (1012) | 0.825 ± 0.021 | 17.43 ± 3.51 m | 0.725 ± 0.056 |
| AW + cross-attention (1014) | 0.759 ± 0.071 | 28.50 ± 12.08 m | 0.827 ± 0.104 |

## 分析

1. **初始 AW-1009 没有在 800 episode 附近稳定超过 FW-1008。** 相比 FW，AW 的 $P_D$ 仅 `+0.003`，RMSE 仅低 `0.29` m，而 $P_{spoof}$ 几乎相同。这支持“动态 reward 本身未带来明显中后期物理指标提升”。
2. **Actor task context 明显退化且 seed 敏感。** 其 RMSE 为 `26.98` m、$P_{spoof}$ 为 `0.829`；seed 42/43 均落入低质量区域，只有 seed 44 接近可用水平。
3. **Critic-only weight 是三种 AW 条件化中损失最小的。** 它相对初始 AW 仍有 $P_D$ 降低、RMSE 与 $P_{spoof}$ 恶化，但没有改变 Actor observation，且没有出现 context/cross-attention 那样的大范围塌陷。因此它可作为负结果中最干净的 value-conditioning 对照。
4. **Cross-attention 没有修复动态 reward 的目标错配。** 其均值 RMSE 达 `28.50` m；seed 43 在该窗口 RMSE `41.36` m、$P_{spoof}=0.911$，拉高了方差。额外 attention 增加了优化自由度，但没有形成可复现的任务平衡改善。
5. **安全仍未在这里得到训练性验证。** 各版本需要结合独立 boundary-stress 测试评估；普通训练分布中的零违规不能作为 Safety Critic 学会主动规避的证据。

![三个任务指标比较](figures/task_metrics_window_750_849.png)

## 原始汇总

每 seed 的窗口均值见 `window_750_849_per_seed.csv`。原始日志保持在 `runs/`，本报告未改动它们。
