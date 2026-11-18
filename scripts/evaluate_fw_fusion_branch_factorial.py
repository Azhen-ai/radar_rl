"""Paired 2x2 weight/residual swaps plus residual-zero controls, full step.

Each donor infers its complete native autoregressive action at the current
state. Branches are spliced AFTER inference, preserving donor action histories.
This evaluates hybrid controllers, not retrained policies or PPO probabilities.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch

from evaluate_checkpoint_curve import ROOT, load_agent
from radar_rl.agents import JointPPOAgent
from radar_rl.geometry import lla_to_enu

TASKS = ("detection", "localization", "spoofing")
CASES = ("AA", "BA", "AB", "BB", "A0", "B0")


class HybridPolicy:
    def __init__(self, agents, case):
        self.agents, self.case = agents, case

    def update(self, *args, **kwargs):
        raise RuntimeError("Evaluation only")

    @torch.no_grad()
    def act(self, observations, physical_directions, global_state=None, *, task_weights=None, deterministic=False):
        if not deterministic:
            raise ValueError("This test requires deterministic actions")
        outputs = {}
        for donor in set(self.case) - {"0"}:
            actor = self.agents[donor].policy.actor
            outputs[donor] = actor.mean_actions(observations, physical_directions,
                                                task_weights=task_weights, global_context=global_state)
        mixed = outputs[self.case[0]].clone()
        if self.case[1] == "0":
            mixed[..., 3:5] = 0
        else:
            mixed[..., 3:5] = outputs[self.case[1]][..., 3:5]
        # Full step is also applied explicitly by the agent.
        mixed[..., 5] = 1
        return mixed, torch.zeros(mixed.shape[0], device=mixed.device), 0.


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = ROOT / "runs/fw_fusion_autoregressive/fw_fusion_autoregressive"
    parser.add_argument("--checkpoint-a", type=Path, default=root / "20261024-144924/checkpoints/episode_000700.pt")
    parser.add_argument("--checkpoint-b", type=Path, default=root / "20261024-162121/checkpoints/episode_000700.pt")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(31001, 31031)))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/测试/fw_fusion_branch_factorial_seed42_seed44_ep700")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Require unique nonempty seeds")
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Use an empty output directory")
    torch.set_num_threads(1)
    a, env, _ = load_agent(args.checkpoint_a, args.device, None)
    b, other_env, _ = load_agent(args.checkpoint_b, args.device, None)
    for section in ("task", "environment", "reward", "radar"):
        if env.config.get(section) != other_env.config.get(section):
            raise ValueError(f"Checkpoint {section} configurations differ")
    if a.residual_scale != b.residual_scale:
        raise ValueError("Residual scales differ")
    agents = {"A": a, "B": b}
    # Verify native inference preserves weights and directional residuals.
    state = env.reset(seed=args.seeds[0], joint=True)
    for name, donor in agents.items():
        original = donor.act_with_details(state, deterministic=True, movement_fraction_override=1.)[1]
        probe = JointPPOAgent(HybridPolicy(agents, name * 2), residual_scale=a.residual_scale,
                              safety_filter=a.safety_filter)
        hybrid = probe.act_with_details(state, deterministic=True, movement_fraction_override=1.)[1]
        np.testing.assert_allclose(original.actions, hybrid.actions, atol=1e-7, rtol=1e-6)
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(checkpoint_a=str(args.checkpoint_a.resolve()), checkpoint_b=str(args.checkpoint_b.resolve()),
                    scene_seeds=args.seeds, cases=list(CASES), deterministic=True, movement_fraction=1.,
                    residual_scale=a.residual_scale, splice="after each donor's native autoregressive inference",
                    semantics="First character selects weights; second selects residual; 0 zeros residual.",
                    diagnostic_logprobs="dummy zeros; not valid for training", config=env.config)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    with (output / "per_step.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = None
        for case in CASES:
            agent = JointPPOAgent(HybridPolicy(agents, case), residual_scale=a.residual_scale,
                                  safety_filter=a.safety_filter)
            for scene_id, scene in enumerate(args.seeds):
                state = env.reset(seed=scene, joint=True)
                episode = dict(case=case, scene_seed=scene, reward=0.,
                               detection_return=0., localization_return=0., spoofing_return=0.,
                               penalty_return=0., steps=0, interventions=0, terminated=0)
                while True:
                    position = lla_to_enu(state.detector_positions, state.reference_lla)
                    moves, details = agent.act_with_details(state, deterministic=True, movement_fraction_override=1.)
                    raw = (details.weights[:, :, None] * state.physical_directions).sum(axis=1) + details.residual
                    norms = np.linalg.norm(raw, axis=1, keepdims=True)
                    heading = np.divide(raw, norms, out=np.zeros_like(raw), where=norms > 1e-12)
                    state, reward, terminated, truncated, info = env.step(moves, joint=True)
                    diagnostics = info["reward_diagnostics"]
                    contributions = {task + "_return": float(diagnostics["components"][task] * diagnostics["weights"][task]) for task in TASKS}
                    penalty = float(diagnostics["constraint_penalty"] + info["terminal_penalty"])
                    if not np.isclose(sum(contributions.values()) - penalty, reward, atol=1e-10):
                        raise AssertionError("Reward decomposition does not reconstruct actual reward")
                    row = dict(case=case, scene_seed=scene, step=int(state.step_index), reward=float(reward),
                               **contributions, penalty_return=penalty, intervention=int(details.intervention),
                               correction_m=details.correction_m,
                               pd=float(info["metrics"]["detection_probability"]),
                               rmse=float(info["metrics"]["localization_rmse"]),
                               pspoof=float(info["metrics"]["spoofing_probability"]))
                    next_position = lla_to_enu(state.detector_positions, state.reference_lla)
                    for radar in range(3):
                        for key, value in zip(("w_det", "w_loc", "w_spoof"), details.weights[radar]):
                            row[f"r{radar+1}_{key}"] = float(value)
                        for coord, axis in enumerate(("east", "north")):
                            row[f"r{radar+1}_heading_{axis}"] = float(heading[radar, coord])
                            row[f"r{radar+1}_residual_{axis}"] = float(details.residual[radar, coord])
                            row[f"r{radar+1}_position_{axis}"] = float(next_position[radar, coord])
                            row[f"r{radar+1}_movement_{axis}"] = float(next_position[radar, coord] - position[radar, coord])
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    episode["reward"] += float(reward)
                    for key, value in contributions.items():
                        episode[key] += value
                    episode["penalty_return"] += penalty
                    episode["steps"] += 1
                    episode["interventions"] += int(details.intervention)
                    if terminated or truncated:
                        episode["terminated"] = int(terminated)
                        break
                rows.append(episode)
                write_csv(output / "per_scene.csv", rows)
                if (scene_id+1) % 5 == 0:
                    print(f"{case}: {scene_id+1}/{len(args.seeds)} scenes", flush=True)
            mean = np.mean([r["reward"] for r in rows if r["case"] == case])
            print(f"{case}: mean reward {mean:.6f}", flush=True)
    keys = ("reward", "detection_return", "localization_return", "spoofing_return", "penalty_return", "interventions")
    summary = {"case_means": {case: {key: float(np.mean([r[key] for r in rows if r['case'] == case])) for key in keys} for case in CASES}}
    contrasts = {"weight_B_minus_A_residual_A": {"BA":1,"AA":-1},
                 "weight_B_minus_A_residual_B": {"BB":1,"AB":-1},
                 "residual_B_minus_A_weight_A": {"AB":1,"AA":-1},
                 "residual_B_minus_A_weight_B": {"BB":1,"BA":-1},
                 "weight_B_minus_A_residual_zero": {"B0":1,"A0":-1},
                 "remove_residual_A": {"A0":1,"AA":-1},
                 "remove_residual_B": {"B0":1,"BB":-1},
                 "native_B_minus_A": {"BB":1,"AA":-1},
                 "interaction": {"BB":1,"AB":-1,"BA":-1,"AA":1}}
    indexed = {(r["case"],r["scene_seed"]):r for r in rows}
    rng = np.random.default_rng(20261118)
    contrast_results = {}
    for name, terms in contrasts.items():
        result = {}
        for key in keys:
            differences = np.asarray([sum(sign * indexed[(case,seed)][key] for case,sign in terms.items()) for seed in args.seeds])
            boot = differences[rng.integers(len(differences), size=(10000,len(differences)))].mean(1)
            result[key] = dict(mean=float(differences.mean()), paired_95ci=np.quantile(boot,[.025,.975]).tolist(),
                               positive_scenes=int((differences > 0).sum()), negative_scenes=int((differences < 0).sum()))
        contrast_results[name] = result
    summary["contrasts"] = contrast_results
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["case_means"], indent=2), flush=True)


if __name__ == "__main__":
    main()
