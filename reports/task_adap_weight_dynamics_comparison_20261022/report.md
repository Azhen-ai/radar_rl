# 四组 task-adaptation 实验的 dynamic weight 演化比较

比较对象：初始 AW-1009、AW+task-context-1011、AW+Critic-weight-1012、AW+cross-attention-1014。每条线是同一版本三个训练 seed 的 episode mean，再取 50-episode moving average；阴影是训练 seed 标准差。

`dynamic reward weight` 是由 task gap softmax 生成的 reward 权重，也是 cross-attention 版本 task token 的数值输入。它不是 Actor 的输出任务融合权重，也不是内部 MultiheadAttention 的 attention score。

## Late phase（801–1000）平均值

| Version | $w_{det}$ | $w_{loc}$ | $w_{spoof}$ | gaps `[det, loc, spoof]` |
|---|---:|---:|---:|---:|
| Initial AW (1009) | `0.082 ± 0.014` | `0.268 ± 0.035` | `0.650 ± 0.022` | `0.19, 0.95, 1.51` |
| AW + context (1011) | `0.033 ± 0.027` | `0.469 ± 0.156` | `0.498 ± 0.130` | `0.29, 2.02, 1.87` |
| AW + Critic weight (1012) | `0.073 ± 0.019` | `0.289 ± 0.047` | `0.638 ± 0.028` | `0.21, 1.10, 1.58` |
| AW + cross-attention (1014) | `0.036 ± 0.038` | `0.497 ± 0.222` | `0.467 ± 0.186` | `0.29, 2.16, 1.86` |

## 解读

- 所有 AW 版本均持续将最小权重给 detection：ID 场景中 detection 相对最容易满足，主要缺口落在 localization 与 spoofing。
- 初始 AW 的权重轨迹最稳定；加入 Actor task context 或 cross-attention 后，seed 间阴影明显变宽，表明不同 seed 会陷入不同的任务优先级状态。
- Critic-only weight 不改变 Actor condition，权重/gap 演化相对接近初始 AW；这与其任务指标退化较小相一致。
- cross-attention 后期 localization/spoofing 权重与 gap 都有较大 seed 方差。高权重伴随高 gap，而非 gap 随训练下降，说明“加大关注”未等价于“问题被解决”。

![Dynamic weight and gap comparison](figures/dynamic_weight_gap_comparison.png)
