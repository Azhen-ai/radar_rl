# AW-JPPO + Actor/Critic task context 实验报告

日期：2026-10-11  
训练数据：`runs\task_adap_context/`  
配置：`configs/task_adap_context.yaml`

## 实验定义

本实验以 AW-JPPO 的动态奖励权重为基础。The normalized task gaps and dynamic reward weights are appended to both Actor tokens and the centralized Critic state. This is an Actor-and-Critic context ablation; it changes the Actor input dimension and optimization landscape.

每个训练 seed 均完成 1,000 episodes；checkpoint 使用同一组 5 个固定 ID validation seeds 的确定性 `mean_reward` 选择 `best.pt`，OOD 结果来自独立固定 OOD seed 集。数值均为三个训练 seed 的均值 ± 样本标准差。

## Selected-checkpoint 结果

| 指标 | ID validation | OOD validation |
|---|---:|---:|
| Dynamic episode reward | 49.37 ± 11.49 | 47.33 ± 4.66 |
| Mean $P_D$ | 0.894 ± 0.029 | 0.172 ± 0.055 |
| Mean RMSE (m) | 15.70 ± 0.91 | 79.77 ± 22.61 |
| Mean $P_{spoof}$ | 0.642 ± 0.161 | 0.949 ± 0.016 |
| Mean maximum task gap | 1.44 ± 0.36 | 4.08 ± 0.67 |
| `outside_threat_zone` step rate | 0.000 ± 0.000 | 0.000 ± 0.000 |

| Training seed | Run | Selected episode | ID reward | ID $P_D$ | ID RMSE | ID $P_{spoof}$ | OOD reward |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | `20261011-200845` | 50 | 45.80 | 0.879 | 15.42 | 0.699 | 51.17 |
| 43 | `20261011-205244` | 125 | 40.08 | 0.875 | 16.71 | 0.767 | 48.68 |
| 44 | `20261011-213650` | 725 | 62.22 | 0.927 | 14.96 | 0.460 | 42.15 |

## 结论

- ID 结果为 $P_D=0.894$、RMSE `15.70` m、$P_{spoof}=0.642$；OOD 的 detection、定位和 anti-spoofing 仍明显退化。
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
python scripts/report_task_adap_experiment.py --variant context --runs-root runs\task_adap_context --output-dir reports\task_adap_context_20261011 --date 2026-10-11
```
