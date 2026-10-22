# AW-JPPO + task-weight cross-attention 实验报告

日期：2026-10-14  
训练数据：`runs\task_adap_cross_attention/`  
配置：`configs/task_adap_cross_attention.yaml`

## 实验定义

本实验以 AW-JPPO 的动态奖励权重为基础。The Actor's causal radar-token states query three task tokens. Each task token combines one current dynamic reward weight with a learned task-identity embedding; the weights are not concatenated to Actor observations. The Critic retains critic-only dynamic-weight input inherited from task_adap_critic_weight; this ablation tests task-conditioned Actor attention rather than direct feature concatenation.

每个训练 seed 均完成 1,000 episodes；checkpoint 使用同一组 5 个固定 ID validation seeds 的确定性 `mean_reward` 选择 `best.pt`，OOD 结果来自独立固定 OOD seed 集。数值均为三个训练 seed 的均值 ± 样本标准差。

## Selected-checkpoint 结果

| 指标 | ID validation | OOD validation |
|---|---:|---:|
| Dynamic episode reward | 48.59 ± 14.18 | 44.84 ± 2.08 |
| Mean $P_D$ | 0.884 ± 0.033 | 0.168 ± 0.058 |
| Mean RMSE (m) | 20.31 ± 5.75 | 96.70 ± 47.31 |
| Mean $P_{spoof}$ | 0.657 ± 0.199 | 0.946 ± 0.022 |
| Mean maximum task gap | 1.64 ± 0.68 | 4.15 ± 0.80 |
| `outside_threat_zone` step rate | 0.000 ± 0.000 | 0.000 ± 0.000 |

| Training seed | Run | Selected episode | ID reward | ID $P_D$ | ID RMSE | ID $P_{spoof}$ | OOD reward |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | `20261014-192304` | 350 | 61.75 | 0.920 | 20.74 | 0.458 | 44.84 |
| 43 | `20261014-201352` | 425 | 33.57 | 0.855 | 25.83 | 0.857 | 42.77 |
| 44 | `20261014-210419` | 50 | 50.46 | 0.877 | 14.36 | 0.657 | 46.92 |

## 结论

- ID 结果为 $P_D=0.884$、RMSE `20.31` m、$P_{spoof}=0.657$；OOD 的 detection、定位和 anti-spoofing 仍明显退化。
- 三个 seed 的 selected episode 并不一致，必须使用 `best.pt`，不能以 `latest.pt` 代替。
- ID/OOD validation 与训练记录均观察到零 `outside_threat_zone` 违规；filter 干预只在 0/3 个训练 seed 中出现。因此这仍是过滤器保护下的零观察违规，不足以证明 Safety Critic 学到了主动避险。
- 与 AW-JPPO 1009 的 ID `P_D=0.937 ± 0.007`、RMSE `8.22 ± 0.71 m`、$P_{spoof}=0.452 ± 0.037$ 相比，本消融不构成稳定性能提升；应作为任务权重条件化的消融记录，而非替代 baseline。

## 可视化

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD comparison](figures/best_id_ood_comparison.png)

![Task and safety diagnostics](figures/task_safety_diagnostics.png)

## 复现

```powershell
python scripts/report_task_adap_experiment.py --variant cross_attention --runs-root runs\task_adap_cross_attention --output-dir reports\task_adap_cross_attention_20261014 --date 2026-10-14
```
