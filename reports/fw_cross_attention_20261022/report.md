# FW-JPPO + fixed-weight cross-attention 实验报告

日期：2026-10-22  
训练数据：`runs\fw_cross_attention/`  
配置：`configs/fw_cross_attention.yaml`

## 实验定义

本实验定义如下。The fixed-weight baseline reward remains unchanged. The Actor alone receives three separate task tokens whose scalar values are the constant fixed objective weights [0.4, 0.3, 0.3]. This is a structural control: task-token identity embeddings and cross-attention projections are trainable, but the token weight values contain no state-dependent priority signal and the Critic input is unchanged.

每个训练 seed 均完成 1,000 episodes；checkpoint 使用同一组 5 个固定 ID validation seeds 的确定性 `mean_reward` 选择 `best.pt`，OOD 结果来自独立固定 OOD seed 集。数值均为三个训练 seed 的均值 ± 样本标准差。

## Selected-checkpoint 结果

| 指标 | ID validation | OOD validation |
|---|---:|---:|
| Episode reward | 73.77 ± 8.97 | 27.46 ± 7.55 |
| Mean $P_D$ | 0.894 ± 0.036 | 0.188 ± 0.071 |
| Mean RMSE (m) | 14.25 ± 8.19 | 83.00 ± 46.48 |
| Mean $P_{spoof}$ | 0.621 ± 0.194 | 0.942 ± 0.021 |
| Mean maximum task gap | 0.00 ± 0.00 | 0.00 ± 0.00 |
| `outside_threat_zone` step rate | 0.000 ± 0.000 | 0.000 ± 0.000 |

| Training seed | Run | Selected episode | ID reward | ID $P_D$ | ID RMSE | ID $P_{spoof}$ | OOD reward |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | `20261022-134140` | 875 | 81.33 | 0.930 | 8.32 | 0.459 | 34.11 |
| 43 | `20261022-143144` | 675 | 63.87 | 0.857 | 23.60 | 0.836 | 19.25 |
| 44 | `20261022-152059` | 225 | 76.12 | 0.895 | 10.84 | 0.567 | 29.03 |

## 结论

- ID 结果为 $P_D=0.894$、RMSE `14.25` m、$P_{spoof}=0.621$；OOD 的 detection、定位和 anti-spoofing 仍明显退化。
- 三个 seed 的 selected episode 并不一致，必须使用 `best.pt`，不能以 `latest.pt` 代替。
- ID/OOD validation 与训练记录均观察到零 `outside_threat_zone` 违规；filter 干预只在 0/3 个训练 seed 中出现。因此这仍是过滤器保护下的零观察违规，不足以证明 Safety Critic 学到了主动避险。
- 与 FW-JPPO 1008 的 ID `P_D=0.932 ± 0.011`、RMSE `8.85 ± 1.64 m`、`P_spoof=0.454 ± 0.058` 相比，本结构消融在 ID/OOD 三项任务上均退化，且训练 seed 方差更大。

## 可视化

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD comparison](figures/best_id_ood_comparison.png)

![Task and safety diagnostics](figures/task_safety_diagnostics.png)

## 复现

```powershell
python scripts/report_task_adap_experiment.py --variant fw_cross_attention --runs-root runs\fw_cross_attention --output-dir reports\fw_cross_attention_20261022 --date 2026-10-22
```
