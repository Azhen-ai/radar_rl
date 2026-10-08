# Safety-aware JointPPO experiment report (2026-10-03)

## Scope

This report covers the three completed safety-aware JointPPO runs from 2026-10-03 (training seeds 42, 43, and 44).  Each run trained for 1,000 episodes and selected `best.pt` by deterministic reward on the same five fixed ID validation seeds.  OOD uses five fixed target-range-shift scenes.  The report and CSV files are reproducible with:

```powershell
python scripts/report_safety_aware_jointppo.py
```

The hard threat-zone filter uses a 1 m numerical margin outside the 5 km exclusion radius.  The Safety Critic target is whether the filter activates in the next five steps.  These runs use the updated six-dimensional action: three fusion weights, two directional residual components, and one movement-fraction logit.

## Selected-checkpoint results

| Metric | ID validation | OOD validation |
|---|---:|---:|
| Episode return | 81.22 ± 1.14 | 32.62 ± 1.46 |
| Mean $P_D$ | 0.930 ± 0.006 | 0.239 ± 0.017 |
| Mean RMSE (m) | 11.49 ± 3.96 | 53.45 ± 6.29 |
| Mean $P_{spoof}$ | 0.442 ± 0.032 | 0.926 ± 0.010 |
| Termination rate | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `outside_threat_zone` step rate | 0.000 ± 0.000 | 0.000 ± 0.000 |

Values are mean ± sample standard deviation across the three training seeds.  They are not confidence intervals across scenes.

| Seed | Run directory | Selected episode | ID selected return | OOD selected return | ID final return |
|---:|---|---:|---:|---:|---:|
| 42 | `runs\20261003-182759\20261003-182759` | 350 | 81.69 | 34.25 | 70.59 |
| 43 | `runs\20261003-191105\20261003-191105` | 125 | 79.92 | 31.43 | 66.84 |
| 44 | `runs\20261003-195401\20261003-195401` | 450 | 82.06 | 32.20 | 74.97 |

The selected ID return is 81.22 ± 1.14; the final-checkpoint ID return is only 70.80 ± 4.07.  Selecting `best.pt`, rather than using `latest.pt`, is therefore necessary.

## Findings

1. **Stable ID baseline.** ID detection is high (`0.930`) with low mean localisation error (`11.49` m), and variation across training seeds is modest.
2. **Range-shift OOD failure.** OOD return retains only 40.2% of ID return.  Detection falls to `0.239`, RMSE rises to `53.45` m, and spoofing probability rises to `0.926`.
3. **Execution-time safety is preserved.** No post-filter threat-zone violation or terminal constraint violation was observed in the training histories or fixed validation sets.
4. **Safety learning is unproven.** There were only 3 filter-active training step(s) across 3,000 episodes (the sole event is seed 42, episode 297).  Almost every future-intervention label is negative, so Safety Critic risk and hinge/intervention losses collapse toward zero.  Zero violations should be reported as a hard-filter result, not evidence that risk-aware avoidance was learned.

## Figures

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD selected-checkpoint comparison](figures/best_id_ood_comparison.png)

![Safety diagnostics](figures/safety_diagnostics.png)

## Required next experiment

Freeze a boundary-stress training/evaluation split: construct target/radar geometries 5.2–8 km from the exclusion boundary and include trajectories that cross it.  Compare raw policy, filter-only, and full Safety Critic variants.  Record raw and executed minimum margin, positive-label rate, intervention rate, correction magnitude, and post-filter violation rate.  Only then can the safety-learning claim be evaluated.
