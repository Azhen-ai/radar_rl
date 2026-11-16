"""Paired full-step test of FW fusion radar generation order.

Radar identities stay attached to the physical radars when their positions in
the autoregressive sequence are reversed.  Actions are mapped back to the
environment's original radar order before execution.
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

from evaluate_checkpoint_curve import evaluate, load_agent


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = ROOT / "runs/fw_fusion_autoregressive/fw_fusion_autoregressive/20261024-153526/checkpoints/episode_000975.pt"
DEFAULT_MANIFEST = ROOT / "reports/测试/fw_fusion_force_full_step_test/test_manifest.json"


class OrderedPolicy:
    def __init__(self, original, order: tuple[int, ...]):
        self.original = original
        self.order = order
        self.inverse = tuple(np.argsort(order).tolist())

    @torch.no_grad()
    def act(self, observations, physical_directions, global_state=None, *, task_weights=None, deterministic=False):
        actions, log_probs = self.original.actor.sample_actions(
            observations[list(self.order)], physical_directions[list(self.order)],
            task_weights=task_weights, global_context=global_state,
            deterministic=deterministic, agent_order=self.order,
        )
        value = self.original.critic(observations, physical_directions, global_state)
        return actions[list(self.inverse)], log_probs[list(self.inverse)], value

    def update(self, *args, **kwargs):
        return self.original.update(*args, **kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/测试/fw_fusion_reverse_order_full_step")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    seeds = [int(seed) for seed in manifest["seeds"]]
    agent, env, episode = load_agent(checkpoint, args.device, None)
    n = agent.policy.actor.num_agents
    if n != 3:
        raise ValueError(f"Expected three radars; checkpoint has {n}.")
    original = agent.policy
    forward = evaluate(agent, env, seeds, force_movement_fraction=1.0)
    agent.policy = OrderedPolicy(original, (2, 1, 0))
    reverse = evaluate(agent, env, seeds, force_movement_fraction=1.0)
    agent.policy = original

    metrics = ("reward", "steps", "terminated", "mean_detection_probability", "mean_localization_rmse", "mean_spoofing_probability")
    rows = []
    summary = {"checkpoint": str(checkpoint), "episode": episode, "test_seeds": seeds,
               "movement_fraction": 1.0, "original_order": [1, 2, 3], "reversed_order": [3, 2, 1],
               "radar_identity_preserved": True, "metrics": {}}
    rng = np.random.default_rng(20261115)
    for a, b in zip(forward, reverse, strict=True):
        if a["scene_seed"] != b["scene_seed"]:
            raise AssertionError("Paired scene seeds differ.")
        row = {"scene_seed": a["scene_seed"]}
        for key in metrics:
            row[f"forward_{key}"] = a[key]
            row[f"reverse_{key}"] = b[key]
            row[f"delta_{key}"] = b[key] - a[key]
        rows.append(row)
    for key in metrics:
        x = np.asarray([r[f"forward_{key}"] for r in rows], dtype=float)
        y = np.asarray([r[f"reverse_{key}"] for r in rows], dtype=float)
        delta = y - x
        boot = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
        summary["metrics"][key] = {
            "forward_mean": float(x.mean()), "reverse_mean": float(y.mean()),
            "reverse_minus_forward": float(delta.mean()),
            "paired_95pct_bootstrap_ci": [float(v) for v in np.quantile(boot, [0.025, 0.975])],
            "scenes_reverse_better": int((delta > 0).sum() if key not in ("mean_localization_rmse", "mean_spoofing_probability") else (delta < 0).sum()),
        }
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "per_scene.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: summary["metrics"][key] for key in metrics}, indent=2))


if __name__ == "__main__":
    main()
