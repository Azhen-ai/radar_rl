# Safety-aware JointPPO experiment report (2026-10-08)

## Scope

This report covers the three completed safety-aware JointPPO runs from 2026-10-08 (training seeds 42, 43, and 44).  Each run trained for 1,000 episodes and selected `best.pt` by deterministic reward on the same five fixed ID validation seeds.  OOD uses five fixed target-range-shift scenes.  The report and CSV files are reproducible with:

```powershell
python scripts/report_safety_aware_jointppo.py --run-prefix 20261008- --experiment-date 2026-10-08 --output-dir report\safety_aware_jointppo_20261008
```

The hard threat-zone filter uses a 1 m numerical margin outside the 5 km exclusion radius.  The Safety Critic target is whether the filter activates in the next five steps.  These runs use the updated six-dimensional action: three fusion weights, two directional residual components, and one movement-fraction logit.  PPO updates use multi-episode on-policy batches of approximately 500 transitions.

## Selected-checkpoint results

| Metric | ID validation | OOD validation |
|---|---:|---:|
| Episode return | 81.42 ± 2.50 | 33.23 ± 2.89 |
| Mean $P_D$ | 0.932 ± 0.011 | 0.247 ± 0.032 |
| Mean RMSE (m) | 8.85 ± 1.64 | 51.65 ± 9.17 |
| Mean $P_{spoof}$ | 0.454 ± 0.058 | 0.927 ± 0.014 |
| Termination rate | 0.000 ± 0.000 | 0.000 ± 0.000 |
| `outside_threat_zone` step rate | 0.000 ± 0.000 | 0.000 ± 0.000 |

Values are mean ± sample standard deviation across the three training seeds.  They are not confidence intervals across scenes.

| Seed | Run directory | Selected episode | ID selected return | OOD selected return | ID final return |
|---:|---|---:|---:|---:|---:|
| 42 | `runs\20261008-172250\20261008-172250` | 850 | 78.53 | 29.95 | 77.68 |
| 43 | `runs\20261008-180509\20261008-180509` | 250 | 82.95 | 35.41 | 79.58 |
| 44 | `runs\20261008-184735\20261008-184735` | 750 | 82.78 | 34.33 | 81.43 |

The selected ID return is 81.42 ± 2.50; the final-checkpoint ID return is only 79.56 ± 1.87.  Selecting `best.pt`, rather than using `latest.pt`, is therefore necessary.

## Findings

1. **Stable ID baseline.** ID detection is high (`0.932`) with low mean localisation error (`8.85` m), and variation across training seeds is modest.
2. **Range-shift OOD failure.** OOD return retains only 40.8% of ID return.  Detection falls to `0.247`, RMSE rises to `51.65` m, and spoofing probability rises to `0.927`.
3. **Execution-time safety is preserved.** No post-filter threat-zone violation or terminal constraint violation was observed in the training histories or fixed validation sets.
4. **Safety learning remains data-limited.** There were only 42 filter-active training step(s) across 3,000 episodes, from 1 of 3 training seeds.  Almost every future-intervention label is negative, so Safety Critic risk and hinge/intervention losses have limited positive supervision.  Zero violations should be reported as a hard-filter result, not evidence that risk-aware avoidance was learned.

## Figures

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD selected-checkpoint comparison](figures/best_id_ood_comparison.png)

![Safety diagnostics](figures/safety_diagnostics.png)

## Required next experiment

Freeze a boundary-stress training/evaluation split: construct target/radar geometries 5.2–8 km from the exclusion boundary and include trajectories that cross it.  Compare raw policy, filter-only, and full Safety Critic variants.  Record raw and executed minimum margin, positive-label rate, intervention rate, correction magnitude, and post-filter violation rate.  Only then can the safety-learning claim be evaluated.
