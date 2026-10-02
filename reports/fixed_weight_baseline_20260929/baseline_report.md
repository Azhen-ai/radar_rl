# FW-JPPO Fixed-Weight Baseline Report

## Scope

This report analyses 3 fixed-weight, physics-guided JointPPO training runs generated on 2026-09-29. The reward is

$$r=0.4P_D+0.3/(1+\mathrm{RMSE}/100)+0.3(1-P_{spoof})-10N_{violation}-25I_{terminal}.$$

Each reported model is the run's `best.pt`, selected from its deterministic ID validation checkpoints. Raw local training artefacts remain under `runs/`; this report is reproducible via `python scripts/report_fixed_weight_baseline.py`.

## Selected-checkpoint results

| Metric | ID validation | OOD validation |
|---|---:|---:|
| Episode return | 85.20 ± 0.06 | 38.54 ± 0.58 |
| Mean $P_D$ | 0.949 ± 0.001 | 0.308 ± 0.010 |
| Mean RMSE (m) | 11.49 ± 2.16 | 40.78 ± 2.39 |
| Mean $P_{spoof}$ | 0.343 ± 0.008 | 0.881 ± 0.005 |
| Termination rate | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `outside_threat_zone` rate | 0.000 ± 0.000 | 0.000 ± 0.000 |

Values are mean ± sample standard deviation across training seeds, not uncertainty across scenes.

| Training seed | Selected episode | Completed episodes | ID selected return | OOD selected return | ID final return |
|---:|---:|---:|---:|---:|---:|
| 42 | 375 | 1000 | 85.16 | 38.19 | 65.16 |
| 43 | 600 | 1000 | 85.18 | 38.21 | 83.74 |
| 44 | 100 | 875 | 85.27 | 39.21 | 82.85 |

## Findings

1. **A strong, stable ID baseline.** The selected policies achieve high detection, low localisation error, lower spoofing success, and zero observed safety violations on the current fixed ID validation set.
2. **Poor range-shift generalisation.** OOD return retains only 45.2% of ID return. The principal losses are detection and anti-spoofing, not constraint satisfaction.
3. **Early stopping is necessary.** At least one seed's final checkpoint substantially underperforms its selected checkpoint; subsequent experiments must compare `best.pt`, never `latest.pt`.
4. **This is validation evidence, not a paper Test result.** The present ID and OOD lists contain five scenes each, and both were observed during checkpoint selection. Freeze separate, unseen Test-ID/Test-OOD seed sets before publishing a main table.

## Figures

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD selected-checkpoint comparison](figures/best_id_ood_comparison.png)

## Next experimental step

Use this version as the frozen `FW-JPPO` baseline. Add Rule-Equal and Rule-Tuned, then evaluate FW-JPPO/AW-JPPO/BO-JPPO with identical training budgets and independent Test-ID/Test-OOD sets. Select checkpoints using a reward-independent, safety-first multi-objective validation criterion before final testing.
