# Initial AW-JPPO (task-adaptive reward) 实验报告

日期：2026-10-09  
训练数据：`runs/`  
配置：`configs/task_adap.yaml`

## 实验定义

本实验以 AW-JPPO 的动态奖励权重为基础。The reward weights are recomputed from the current detection, localization, and anti-spoofing task gaps; Actor and Critic otherwise retain the base JointPPO inputs. This is the initial dynamic-reward-weight AW-JPPO reference, before task-context, Critic-only weight, and cross-attention ablations.

每个训练 seed 均完成 1,000 episodes；checkpoint 使用同一组 5 个固定 ID validation seeds 的确定性 `mean_reward` 选择 `best.pt`，OOD 结果来自独立固定 OOD seed 集。数值均为三个训练 seed 的均值 ± 样本标准差。

## Selected-checkpoint 结果

| 指标 | ID validation | OOD validation |
|---|---:|---:|
| Dynamic episode reward | 64.94 ± 3.34 | 38.20 ± 2.89 |
| Mean $P_D$ | 0.937 ± 0.008 | 0.259 ± 0.028 |
| Mean RMSE (m) | 8.22 ± 0.87 | 48.63 ± 6.13 |
| Mean $P_{spoof}$ | 0.452 ± 0.045 | 0.926 ± 0.011 |
| Mean maximum task gap | 0.87 ± 0.09 | 3.13 ± 0.21 |
| `outside_threat_zone` step rate | 0.000 ± 0.000 | 0.000 ± 0.000 |

| Training seed | Run | Selected episode | ID reward | ID $P_D$ | ID RMSE | ID $P_{spoof}$ | OOD reward |
|---:|---|---:|---:|---:|---:|---:|---:|
| 42 | `20261009-213015` | 625 | 61.16 | 0.930 | 9.22 | 0.503 | 41.52 |
| 43 | `20261009-221424` | 625 | 67.50 | 0.946 | 7.66 | 0.416 | 36.24 |
| 44 | `20261009-225833` | 525 | 66.16 | 0.937 | 7.76 | 0.438 | 36.84 |

## 结论

- ID 结果为 $P_D=0.937$、RMSE `8.22` m、$P_{spoof}=0.452$；OOD 的 detection、定位和 anti-spoofing 仍明显退化。
- 三个 seed 的 selected episode 并不一致，必须使用 `best.pt`，不能以 `latest.pt` 代替。
- ID/OOD validation 与训练记录均观察到零 `outside_threat_zone` 违规；filter 干预只在 1/3 个训练 seed 中出现。因此这仍是过滤器保护下的零观察违规，不足以证明 Safety Critic 学到了主动避险。
- 本报告定义初始 AW-JPPO 参考结果；后续任务条件化方法应与此报告在相同 fixed ID/OOD validation 协议下比较。

## 可视化

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD comparison](figures/best_id_ood_comparison.png)

![Task and safety diagnostics](figures/task_safety_diagnostics.png)

## 复现

```powershell
python scripts/report_task_adap_experiment.py --variant initial_aw --runs-root runs --run-prefix 20261009- --output-dir reports\task_adap_initial_aw_20261009 --date 2026-10-09
```
