# AW + cross-attention 的 dynamic weight 演化

对象：`runs/task_adap_cross_attention/` 的 seeds 42、43、44。  
图中每条线为训练采样 episode 内的 step-average，再取 50-episode moving average；虚线为该 seed 以固定 ID reward 选出的 `best.pt`。

## 可观察的量

图中第一行是 task token 的数值输入：`[w_detection, w_localization, w_spoofing]`。它们由 task-adaptive reward 的 gap softmax 产生，并随 transition 存入 PPO rollout buffer。第二行是产生这些权重的 task gaps；第三行是各归一化 reward component（detection=`P_D`，localization=`1/(1+RMSE/100)`，spoofing=`1-P_spoof`）。

这**不是** MultiheadAttention 内部的 QK attention score：历史训练没有保存该张量，且实现中 `need_weights=False`。要观察每个 radar token 对三个 task token 的注意力，必须在下一次训练/评估时显式记录 attention map。

## Late phase（episodes 801–1000）

| Seed | Run | 平均 dynamic weights `[det, loc, spoof]` | 平均 gaps `[det, loc, spoof]` |
|---:|---|---|---|
| 42 | `20261014-192304` | `0.079, 0.272, 0.649` | `0.202, 0.997, 1.534` |
| 43 | `20261014-201352` | `0.008, 0.716, 0.276` | `0.348, 3.276, 2.071` |
| 44 | `20261014-210419` | `0.021, 0.503, 0.476` | `0.316, 2.218, 1.963` |

## 读图要点

- 若某项 gap 上升，其 dynamic weight 通常会升高；但这是 softmax 的**相对重分配**，并不保证该项原始指标随后改善。
- 特别应关注 seed 43：其 localization/spoofing gap 长期偏大，权重在两者之间重分配，但 RMSE 与 $P_{spoof}$ 并未收敛。这是动态 scalar reward 没能稳定解决任务缺口的直接训练过程证据。
- seed 44 的 selected best 很早，后续 weight/gap 曲线若持续恶化，说明保存 `best.pt` 的必要性，而非模型后期仍在单调学习。

![Dynamic weights, gaps, and components](figures/dynamic_weight_gap_component_evolution.png)
