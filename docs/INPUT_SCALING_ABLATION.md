# Input Scaling Ablation

## Research question

Does heterogeneous input scaling limit state-dependent policy learning, and
does its effect differ between physics-guided fusion and direct action prediction?

The experiment is a 2x2 comparison: policy parameterization (physical fusion /
direct action) x feature representation (original units / fixed scaling).
Previously trained unscaled runs provide the original-units conditions. Retrain
both scaled conditions from initialization using seeds 42, 43, and 44.

## Fixed scaling protocol

| Feature | Transformation |
|---|---|
| Actor radar East/North coordinates | divide by 10000 m |
| Actor target East/North coordinates | divide by 10000 m |
| Actor time index | divide by task.max_steps |
| Critic global radar and target coordinates | divide by 10000 m |
| Existing scalar physics-derived features | retained with their original transforms |
| Physical direction vectors | retained without additional scaling in fusion; excluded from direct networks |

The value critic and safety critic receive the scaled local observations and
global state. The full_v1 global state has no time coordinate; no feature is
added. All feature dimensions, ordering, and coordinate origin remain the same.
This is fixed position/time scaling, not running mean/std standardization, and
it does not switch to relative coordinates or clip the inputs. OOD coordinates
use the same denominator, including values outside [-1,1]. No dataset statistics
or test scenes are used to choose the transform.

Positions, distances, margins, speed limits, reward calculations and safety
filter inputs inside the simulator remain in physical units. Scaling is applied
only to the observation/global-state arrays returned to the networks. The
checkpoint's resolved config preserves the transform for evaluation and resume.
Configurations without input_scaling.enabled preserve the prior representation.
The optional compact_relative_v1 layout is deliberately a separate experiment;
combining it with this scaling option raises an error.

## Training commands (PowerShell, repository root)

Physics-guided fusion:

```powershell
python scripts/train_jointppo.py --config configs/fw_fusion_scaled_inputs.yaml --device cuda --output-root runs/fw_fusion_scaled_inputs
```

Direct action:

```powershell
python scripts/train_jointppo.py --config configs/fw_direct_action_scaled_inputs.yaml --device cuda --output-root runs/fw_direct_action_scaled_inputs
```

Both inherit 1000 episodes per seed and seeds [42,43,44]. Use --device cpu if
needed. Learning rates, PPO/GAE settings, exploration settings, reward, training
scenes, validation scenes, architecture and safety settings are inherited from
each corresponding unscaled parent. Compare each scaled method against its own
unscaled parent as well as against the other policy parameterization.
Use new training runs; changing input units on an already trained unscaled
checkpoint is not this ablation.

## Frozen Test-ID evaluation

Native-policy full checkpoint curve, for fusion:

```powershell
python scripts/evaluate_checkpoint_curve.py --run runs/fw_fusion_scaled_inputs --seeds (31001..31030) --output-dir reports/测试/fw_fusion_scaled_inputs/native
```

For direct action:

```powershell
python scripts/evaluate_checkpoint_curve.py --run runs/fw_direct_action_scaled_inputs --seeds (31001..31030) --output-dir reports/测试/fw_direct_action_scaled_inputs/native
```

For each full-step control add --force-movement-fraction 1 and use a separate
output directory ending in full_step. Existing checkpoint loading constructs the
environment from its embedded config, so evaluation applies the same scaling.
Use validation-selected checkpoints for headline comparisons; complete test
curves characterize training dynamics and do not select a winner on the test set.

Performance changes alone do not establish the mechanism. Check input/output
sensitivity, critic accuracy, gradient consistency and PPO KL/early-stop metrics
to determine whether scaling actually improved state-dependent learning.
