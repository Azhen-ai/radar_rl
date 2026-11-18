# Direct-Action PPO baseline

## Experimental definition

The Direct-Action PPO baseline retains the same observation vector, including
scalar physics-derived features, as fw_fusion. Physical direction vectors are
excluded from the actor, value critic, and safety critic. The direction encoder
and Dirichlet fusion head are removed. The actor predicts a two-dimensional raw
direction vector and a movement-fraction logit through a diagonal tanh-Normal
distribution. The raw direction is normalized before execution:

`heading = raw_direction / ||raw_direction||`

`displacement = speed * dt * (movement_logit + 1)/2 * heading`

A zero direction produces zero displacement. Directions use the East/North
coordinate convention. The existing safety filter and environment constraints
remain active and may shorten a requested movement.

This baseline tests the combined contribution of physical direction inputs
and fusion-based action parameterization. It retains SNR, Pd, localization
score, spoofing probability, and other scalar features in the observations.
It is not a baseline that removes all physics-derived information.

## Architecture and optimization

- Shared `JointTransformerActor` with `action_parameterization: direct`.
- Observation encoding and agent identity are fused; the physical direction
  encoder is absent. Thus the fusion input has 2H features instead of 3H.
- Same interleaved state/action tokens, causal ordering 1→2→3, hidden width,
  Transformer depth, and attention heads as fw_fusion.
- Action dimension is **3**: `[raw_east, raw_north, movement_logit]`.
  There are no fusion weights or additive directional residuals.
- PPO scores the sampled bounded vector BEFORE direction normalization, and
  stores that vector for probability-ratio evaluation. This is a latent action
  policy with a deterministic environment action map. Its entropy is not the
  entropy of the normalized heading distribution.
- `mean_actions` remains differentiable for the existing safety loss.
- Value and safety critics use observations/global state without direction
  vectors. Global state and observation contents are otherwise unchanged.
- Learning rate, GAE, PPO clipping, update schedule, reward, safety losses,
  seeds, and validation protocol are inherited from fw_fusion.
- Continuous entropy coefficient/annealing and latent std bounds are retained.
  Dirichlet entropy is absent. The old residual-only std-target penalty is
  disabled because the direction output now has a different role.
- Parameter count is consequently smaller; this is a controlled backbone and
  training-budget comparison, not exact parameter-count matching.

The environment still computes physical direction vectors as part of its state
API, and the rollout format still carries them for compatibility. The three
networks do not consume their values; tests verify invariance to changing them.

## Training

From the repository root, run all three configured seeds (42, 43, 44), 1000
episodes per seed:

```powershell
python scripts/train_fw_direct_action.py --device cuda
```

CPU:

```powershell
python scripts/train_fw_direct_action.py --device cpu
```

The wrapper uses `configs/fw_direct_action.yaml` and writes timestamped runs
under `runs/fw_direct_action`. All standard trainer options are supported.
Equivalent shared-trainer invocation:

```powershell
python scripts/train_jointppo.py --config configs/fw_direct_action.yaml --device cuda --output-root runs/fw_direct_action
```

Resume one direct-action run with its own checkpoint and exactly one seed:

```powershell
python scripts/train_fw_direct_action.py --device cuda --seeds 42 --resume runs/fw_direct_action/TIMESTAMP/latest.pt
```

Use checkpoints trained with this baseline; physical-fusion checkpoint shapes
and action semantics differ.

## Diagnostics and evaluation

Checkpoints embed the resolved config, so existing evaluation/loading scripts
reconstruct the direct-action architecture automatically. PPO diagnostics include
`ppo_grad_l2_raw_direction_mean_head`, `ppo_grad_l2_raw_direction_std_head`,
movement-head gradients and `probe_raw_direction_abs_change`. Training rows
include `mean_raw_direction_std` and `raw_direction_saturation_rate`.
Internal tensor/distribution names retain some `residual_*` terminology for
compatibility; direct-action mode has no directional residual or weight head.

For native-policy evaluation on the same 30 Test-ID scenes, use
`scripts/evaluate_checkpoint_curve.py`, passing the run directory and
`--seeds 31001 ... 31030` (expand all integers). Add
`--force-movement-fraction 1` for the full-step control. Report both native and
full-step results across seeds. Residual-zero and physical weight-swap tests do
not apply to direct-action models.

No observation normalization or coordinate-layout changes are introduced in
this baseline. Those should be evaluated as separate factors if needed.
