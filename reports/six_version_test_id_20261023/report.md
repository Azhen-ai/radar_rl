# Six-version independent Test-ID evaluation

All models are their pre-existing `best.pt` checkpoints. Actions are deterministic. No test scene is used for training, validation, or checkpoint selection.

Test-ID contains 30 IID fixed seeds plus a 36-scene stratified coverage set (three target-distance rings × twelve target-bearing sectors), all inside the original target-spawn disc. The table first averages each model over all 66 scenes, then reports mean ± sample SD across the three training seeds.

| Version | $P_D$ ↑ | RMSE (m) ↓ | $P_{spoof}$ ↓ |
|---|---:|---:|---:|
| FW-JPPO | 0.853 ± 0.023 | 17.03 ± 6.10 | 0.662 ± 0.058 |
| AW-JPPO | 0.862 ± 0.017 | 14.11 ± 1.85 | 0.659 ± 0.046 |
| AW+context | 0.767 ± 0.068 | 24.35 ± 5.70 | 0.802 ± 0.104 |
| AW+critic-weight | 0.852 ± 0.015 | 15.61 ± 2.85 | 0.684 ± 0.052 |
| AW+cross-attention | 0.746 ± 0.085 | 29.60 ± 13.31 | 0.811 ± 0.118 |
| FW+cross-attention | 0.771 ± 0.094 | 24.53 ± 14.52 | 0.787 ± 0.116 |

![Aggregate metrics](figures/test_id_metrics.png)

## Representative trajectories

For each version, the displayed checkpoint is the training seed whose mean Test-ID return is closest to that version's three-seed mean. Every plot uses the identical representative Test-ID scene, recorded in `test_manifest.json`; this selection is automatic and is not a best-case visualisation.

![FW-JPPO](figures/trajectory_FW_JPPO.png)

![AW-JPPO](figures/trajectory_AW_JPPO.png)

![AW+context](figures/trajectory_AW_context.png)

![AW+critic-weight](figures/trajectory_AW_critic_weight.png)

![AW+cross-attention](figures/trajectory_AW_cross_attention.png)

![FW+cross-attention](figures/trajectory_FW_cross_attention.png)
