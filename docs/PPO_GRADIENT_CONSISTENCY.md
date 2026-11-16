# PPO 权重头梯度一致性诊断

脚本：`scripts/diagnose_ppo_gradient_consistency.py`。在项目根目录运行，CPU/CUDA 均可。
加载 checkpoint 中的 Actor、Critic、配置和安全机制，冻结参数采集随机策略轨迹。
不调用优化器，不修改 checkpoint；独立数据上的小步探测只临时修改内存中的权重头，随后恢复。

## 快速检查

下面只采集 8 个 episode，检查脚本及概率回放是否正常，不能用于科学结论：

```powershell
python scripts/diagnose_ppo_gradient_consistency.py --checkpoint runs/fw_fusion_autoregressive/fw_fusion_autoregressive/20261024-153526/checkpoints/episode_000975.pt --batches 4 --base-episodes 1 --scales 1 2 --output-dir reports/测试/gradient_consistency_smoke
```

## 正式诊断

```powershell
python scripts/diagnose_ppo_gradient_consistency.py --checkpoint runs/fw_fusion_autoregressive/fw_fusion_autoregressive/20261024-153526/checkpoints/episode_000975.pt --batches 20 --scales 1 4 16 --output-dir reports/测试/gradient_consistency_seed43_ep975
```

默认 base-episodes 从 checkpoint 的 `rollout_episodes` 读取，当前 fw_fusion 通常为 5。
正式命令每个尺度有 20 个独立数据批，每批分别含 5、20、80 个 episode。
同一批的三个尺度复用完整 episode 前缀，实际总采集量为 `20*80=1600` 个 episode，
不是 2100。不同批次的场景 seed 不重复，动作 RNG seed 也不重复。
这可能需要较长时间；可先用 `--batches 10 --scales 1 4`（共 200 个 episode）作探索。
所有采样保持原步长策略、随机动作、安全过滤和决策顺序，不强制满步长。

`--checkpoint` 可重复传入，对多个 checkpoint 使用同一套场景/动作 seed 以便比较。
换设备只需复制代码与模型、修改 checkpoint 路径，可加 `--device cuda`。
默认 `--threads 1` 减少小模型 CPU 推理的线程开销。
`--chunk-size 128` 仅控制前向/反向的内存大小，不改变统计数据批大小。
输出目录必须为空，防止覆盖旧实验。运行时逐批打印进度并保存中间 CSV/梯度向量。

## 与训练一致的计算

- 完整 episode 之间截断 GAE。termination 和 time limit 都按当前训练语义结束，不额外 bootstrap。
- 在每个数据批全部时间步上标准化 advantage，使用总体标准差，然后屏蔽 safety intervention 时间步。
- 按整批未屏蔽样本数归一化 PPO clipped surrogate，梯度采用最大化目标的方向。
- 原始联合动作 log probability 是所有雷达 log probability 的和。
- 梯度是在冻结策略起点计算的，不包含后续 PPO epoch、Adam、梯度裁剪、熵奖励和安全辅助损失。
- 比较权重头、方向修正均值/标准差头、步长均值/标准差头。各头共用同一批数据和 advantage。
- 概率回放误差大于 `1e-3` 时中止，避免用不一致的采样/评估数据得出结论。
- 要求 checkpoint 的 dropout 为 0。非零 dropout 的训练/推理随机性需要单独的协议。

## 输出与解释

每个 checkpoint 有独立子目录：

| 文件 | 含义 |
|---|---|
| manifest.json | checkpoint 路径与 SHA256、完整配置、随机种子及协议 |
| episodes.csv | 独立 episode 的场景 seed、动作 seed、回报、长度和终止情况 |
| batch_gradients.csv | 每批各头的梯度范数、advantage 分布、有效样本数、回放误差 |
| gradient_vectors.npz | 各尺度、各输出头的完整上升梯度向量，便于重新分析 |
| pairwise_cosines.csv | 不同数据批梯度之间的 cosine；零梯度记为空，不能当成 0 |
| consistency.csv / summary.json | 梯度方向、抵消程度、噪声及独立数据探测的汇总 |
| transfer.csv | 每对独立数据之间，沿权重头梯度做正向/反向小步的目标变化 |

`cosine_mean` 和 `cosine_negative_fraction` 描述所有批次对。
这些批次对共享数据，不能把 190 对 cosine 当成 190 次独立实验。
因此另用 `(0,1),(2,3),...` 的不重叠数据对计算 `independent_cosine_mean` 和其 bootstrap 95% 区间。
20 个数据批仅有 10 个独立对，区间仍可能很宽；smoke 的区间没有实用统计意义。

`cancellation_ratio = ||mean(g)|| / mean(||g||)` 越小，批次梯度抵消越明显。
它有有限批次数的正偏，纯噪声也不会恰好为 0，不能机械设阈值。

补充报告 `batch_noise_power = sum(||g_b-mean(g)||²)/(B-1)`，
及 `corrected_signal_power = ||mean(g)||² - batch_noise_power/B`。
后者是针对独立同分布数据批的有限批次数修正，允许为负；为负表示无法解析出信号，不代表梯度严格为零。
`signal_to_batch_noise` 为修正后信号幅度 / 单批噪声幅度（负信号功率按 0 截断）。
这些量描述当前训练语义的期望 PPO 梯度，不保证等于真实回报梯度。

## 独立数据上的小步探测

对 `(0,1),(2,3),...`，两个方向都做：用 A 的权重头梯度，在 A 和 B 的固定轨迹上检查 PPO 目标变化。
步长默认是权重头参数总范数的 `1e-4,3e-4,1e-3`，沿梯度单位向量移动。
同时测试反方向，以识别数值误差或步长过大。每个候选都从原参数出发，保持原 old logprob 和 advantage。
移动量是欧氏梯度探测，不是实际 Adam 训练步长。

`train_objective_delta > 0` 表示 A 上改善，`heldout_objective_delta > 0` 表示 B 也支持这个方向。
`approx_kl` 使用样本非负估计 `mean(exp(log_ratio)-1-log_ratio)`，只统计未屏蔽样本。
若 KL 较大或正向连 A 都变差，应检查更小步长，不能直接归因于数据噪声。
两个互换方向共享一对数据，不能把 directed_transfers 的数量当成独立重复次数。
这个检查只评价 surrogate 泛化；没有执行新策略 rollout，不能声称任务回报因此提高。

支持“原数据量不足”的模式是：1 倍数据方向弱且跨批次改善不稳定，增至 4/16 倍后方向一致性与
独立数据改善比例上升。若始终不稳定，只能说在已测 checkpoint/预算下未检出稳定方向。
若权重头比同批步长头更不稳定，可以支持分支之间信噪比不同的解释，仍不能独自定位到物理方向几何或 Critic 误差。
