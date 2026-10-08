# Safety-aware JointPPO — 2026-10-03 experiment record

## Scope and provenance

- Code baseline: Git `d248792` plus the local, uncommitted safety-aware update.
- Common task: 3 radars, 100 steps per episode, 300 m/s, target spawn centre
  `(0, 50 km)`, spawn radius `20 km`, and threat radius `5 km`.
- Training: 1,000 episodes per seed; seeds `42`, `43`, and `44`.
- Selection: every 25 episodes, deterministic evaluation on five fixed ID and
  five fixed OOD seeds; `best.pt` maximises ID mean reward.
- OOD condition: target spawn centre `(0, 75 km)`, radius `25 km`.
- Safety configuration: segment-level threat-zone filter (1 m numerical
  margin), future-risk horizon 5, threshold 0.1, safety coefficient 0.5,
  intervention coefficient 0.25.

The corresponding run directories are nested timestamp directories:

| Training seed | Run directory | Best checkpoint |
|---:|---|---:|
| 42 | `runs/20261003-182759/20261003-182759` | episode 350 |
| 43 | `runs/20261003-191105/20261003-191105` | episode 125 |
| 44 | `runs/20261003-195401/20261003-195401` | episode 450 |

## Fixed-validation result at each seed's best checkpoint

Each cell is the mean over the five fixed scenes for that seed; the reward
standard deviation is across those scenes.

| Seed | ID reward | ID Pd | ID RMSE (m) | ID P(spoof) | OOD reward | OOD Pd | OOD RMSE (m) | OOD P(spoof) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 81.69 ± 12.79 | 0.936 | 7.97 | 0.457 | 34.25 ± 13.45 | 0.257 | 47.18 | 0.925 |
| 43 | 79.92 ± 13.03 | 0.930 | 15.77 | 0.463 | 31.43 ± 12.64 | 0.237 | 59.75 | 0.936 |
| 44 | 82.06 ± 13.64 | 0.924 | 10.71 | 0.405 | 32.20 ± 12.28 | 0.224 | 53.42 | 0.917 |
| **Mean ± sample SD across training seeds** | **81.22 ± 1.14** | **0.930 ± 0.006** | **11.49 ± 3.96** | **0.442 ± 0.032** | **32.62 ± 1.46** | **0.239 ± 0.017** | **53.45 ± 6.29** | **0.926 ± 0.010** |

## Training and checkpoint-selection observations

- All 3,000 episodes reached the 100-step truncation; no environment terminal
  constraint violation occurred in this version.
- Selecting `best.pt` matters: the final checkpoint's mean ID reward over the
  three seeds was `70.80 ± 4.07`, versus `81.22 ± 1.14` for the selected
  checkpoints.  The selected checkpoint episodes differ substantially
  (125, 350, 450), so a fixed final-episode choice would be unreliable.
- ID behaviour is reproducible across seeds.  OOD behaviour is consistently
  poor: OOD reward is about 40% of ID reward, detection probability falls from
  about 0.93 to 0.24, RMSE rises from about 11.5 m to 53.5 m, and spoofing
  probability rises to about 0.93.
- In the later portion of seed 44, the directional residual grew more
  saturated despite entropy annealing.  This supports retaining checkpoint
  selection rather than interpreting the final policy as the best policy.

## Safety evidence and limitation

The execution-level safety result is unambiguous: the recorded
`outside_threat_zone_rate` is zero for all three training runs and all fixed
ID/OOD validation scenes.

However, this is **not sufficient evidence that the Safety Critic learned a
general risk boundary**:

- Seeds 43 and 44 recorded no filter intervention.
- Seed 42 had one intervention event, in episode 297: intervention rate 0.03
  (three steps of its 100-step rollout) and mean correction 56.18 m.
- Consequently, the future-intervention labels are almost entirely negative;
  the Safety Critic's BCE loss, predicted risk, hinge loss, and intervention
  loss rapidly collapse toward zero.

The hard filter prevents execution-time violation, while the present normal
task distribution supplies almost no positive safety-learning examples.  This
record may claim zero observed post-filter violations, but must not claim that
Safety Critic-guided avoidance has been demonstrated.

## Required follow-up experiment

Create a separate, fixed boundary-stress split.  Place selected radar/target
geometries just outside the 5 km boundary (for example 5.2–8 km), with action
directions that can cross it.  Compare:

1. raw policy without the filter;
2. the hard filter without Safety Critic loss; and
3. the full safety-aware policy.

Record raw and executed minimum threat margin, positive-label prevalence,
intervention rate, correction magnitude, and post-filter violation rate.  A
successful result needs zero executed violations *and* a declining
intervention/correction trend on this stress split.
