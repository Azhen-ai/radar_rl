# AW-JPPO + Critic-only dynamic weight 实验报告

日期：2026-10-12  
训练数据：`runs\task_adap_critic_weight/`  
配置：`configs/task_adap_critic_weight.yaml`

## 实验定义

本实验以 AW-JPPO 的动态奖励权重为基础。Only the three current dynamic reward weights are added to the centralized Critic input. Actor observations and actions are unchanged. This isolates value-conditioning by the reward priority from direct Actor conditioning.

每个训练 seed 均完成 1,000 episodes；checkpoint 使用同一组 5 个固定 ID validation seeds 的确定性 `mean_reward` 选择 `best.pt`，OOD 结果来自独立固定 OOD seed 集。数值均为三个训练 seed 的均值 ± 样本标准差。

## Selected-checkpoint 结果

| 指标 | ID validation | OOD validation |
|---|---:|---:|
| Dynamic episode reward | 63.15 ± 3.91 | 39.88 ± 4.13 |
| Mean $P_D$ | 0.932 ± 0.009 | 0.244 ± 0.020 |
| Mean RMSE (m) | 8.86 ± 1.37 | 52.53 ± 8.73 |
| Mean $P_{spoof}$ | 0.476 ± 0.052 | 0.932 ± 0.011 |
| Mean maximum task gap | 0.92 ± 0.12 | 3.27 ± 0.30 |
| `outside_threat_zone` step rate | 0.000 ± 0.000 | 0.000 ± 0.000 |

| Training seed | Run | Selected episode | ID reward | ID $P_D$ | ID RMSE | ID $P_{spoof}$ | OOD reward |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | `20261012-175608` | 650 | 58.95 | 0.922 | 10.18 | 0.532 | 43.83 |
| 43 | `20261012-184028` | 175 | 63.82 | 0.938 | 8.95 | 0.465 | 40.24 |
| 44 | `20261012-192452` | 675 | 66.68 | 0.937 | 7.45 | 0.431 | 35.59 |

## 结论

- ID 结果为 $P_D=0.932$、RMSE `8.86` m、$P_{spoof}=0.476$；OOD 的 detection、定位和 anti-spoofing 仍明显退化。
- 三个 seed 的 selected episode 并不一致，必须使用 `best.pt`，不能以 `latest.pt` 代替。
- ID/OOD validation 与训练记录均观察到零 `outside_threat_zone` 违规；filter 干预只在 1/3 个训练 seed 中出现。因此这仍是过滤器保护下的零观察违规，不足以证明 Safety Critic 学到了主动避险。
- 与 AW-JPPO 1009 的 ID `P_D=0.937 ± 0.007`、RMSE `8.22 ± 0.71 m`、$P_{spoof}=0.452 ± 0.037$ 相比，本消融不构成稳定性能提升；应作为任务权重条件化的消融记录，而非替代 baseline。

## 可视化

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD comparison](figures/best_id_ood_comparison.png)

![Task and safety diagnostics](figures/task_safety_diagnostics.png)

## 复现

```powershell
python scripts/report_task_adap_experiment.py --variant critic_weight --runs-root runs\task_adap_critic_weight --output-dir reports\task_adap_critic_weight_20261012 --date 2026-10-12
```
