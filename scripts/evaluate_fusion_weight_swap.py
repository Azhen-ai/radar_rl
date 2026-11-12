"""Cross-swap the fusion-weight branch of two JointPPO checkpoints.

Examples from repository root::

    python scripts/evaluate_fusion_weight_swap.py --device cpu
    python scripts/evaluate_fusion_weight_swap.py --seeds 31001 31002 31003 --output-dir artifacts/weight_swap_smoke

Each recipient actor supplies residual and movement fraction. The donor actor
supplies only its deterministic three-component fusion weights at the current
state. The environment and safety filter are unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar_rl.agents import JointPPOAgent
from scripts.analyze_policy_conditioning import load_agent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    root = ROOT / "runs" / "fw_fusion_autoregressive" / "fw_fusion_autoregressive" / "20261024-153526" / "checkpoints"
    p.add_argument("--checkpoint-700", type=Path, default=root / "episode_000700.pt")
    p.add_argument("--checkpoint-975", type=Path, default=root / "episode_000975.pt")
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(31001, 31031)))
    p.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "测试" / "fw_fusion_weight_swap_test")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


class SwappedPolicy:
    def __init__(self, recipient, donor) -> None:
        self.recipient = recipient
        self.donor = donor

    def update(self, *args, **kwargs):
        raise RuntimeError("The swapped policy is evaluation only.")

    @torch.no_grad()
    def act(self, observations, physical_directions, global_state=None, *, task_weights=None, deterministic=False):
        if not deterministic:
            raise ValueError("The weight swap is defined for deterministic evaluation.")
        actions, log_probs, value = self.recipient.policy.act(
            observations, physical_directions, global_state,
            task_weights=task_weights, deterministic=True,
        )
        if self.recipient is self.donor:
            return actions, log_probs, value
        kwargs = {}
        if task_weights is not None:
            kwargs["task_weights"] = task_weights
        if self.donor.policy.actor.global_context_dim:
            kwargs["global_context"] = global_state
        donor_actions = self.donor.policy.actor.mean_actions(observations, physical_directions, **kwargs)
        mixed = torch.cat((donor_actions[..., :3], actions[..., 3:]), dim=-1)
        return mixed, log_probs, value


@torch.no_grad()
def evaluate(agent: JointPPOAgent, env, seeds: list[int], full_step: bool, recipient_ep: int, donor_ep: int) -> list[dict]:
    rows = []
    for seed in seeds:
        state = env.reset(seed=seed, joint=True)
        rewards, pds, rmses, spoofs, interventions = [], [], [], [], []
        while True:
            actions, details = agent.act_with_details(
                state, deterministic=True,
                movement_fraction_override=1.0 if full_step else None,
            )
            state, reward, terminated, truncated, info = env.step(actions, joint=True)
            metrics = info["metrics"]
            rewards.append(float(reward))
            pds.append(float(metrics["detection_probability"]))
            rmses.append(float(metrics["localization_rmse"]))
            spoofs.append(float(metrics["spoofing_probability"]))
            interventions.append(int(details.intervention))
            if terminated or truncated:
                break
        rows.append({
            "recipient": recipient_ep, "weight_donor": donor_ep,
            "full_step": int(full_step), "scene_seed": seed,
            "reward": float(sum(rewards)), "steps": len(rewards),
            "terminated": int(terminated), "intervention_rate": float(np.mean(interventions)),
            "mean_pd": float(np.mean(pds)), "mean_rmse": float(np.mean(rmses)),
            "mean_spoof": float(np.mean(spoofs)),
        })
    return rows


def paired_stats(rows: list[dict], recipient: int, full_step: bool) -> dict:
    selected = [row for row in rows if row["recipient"] == recipient and row["full_step"] == int(full_step)]
    indexed = {(row["weight_donor"], row["scene_seed"]): row for row in selected}
    seeds = sorted({row["scene_seed"] for row in selected})
    old = np.array([indexed[(700, seed)]["reward"] for seed in seeds])
    new = np.array([indexed[(975, seed)]["reward"] for seed in seeds])
    delta = new - old
    rng = np.random.default_rng(42)
    resampled = delta[rng.integers(0, len(delta), size=(10000, len(delta)))].mean(axis=1)
    return {
        "recipient": recipient, "full_step": full_step,
        "reward_weight_700": float(old.mean()),
        "reward_weight_975": float(new.mean()),
        "delta_975_minus_700": float(delta.mean()),
        "paired_95pct_bootstrap_ci": np.percentile(resampled, [2.5, 97.5]).tolist(),
        "scenes_improved": int((delta > 0).sum()), "scenes_worsened": int((delta < 0).sum()),
        "number_of_scenes": len(seeds),
    }


def main() -> None:
    args = parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must be nonempty and unique")
    agent_700, env, _ = load_agent(args.checkpoint_700, args.device)
    agent_975, _, _ = load_agent(args.checkpoint_975, args.device)
    agents = {700: agent_700, 975: agent_975}
    rows = []
    for full_step in (False, True):
        for recipient_ep in (700, 975):
            for donor_ep in (700, 975):
                recipient, donor = agents[recipient_ep], agents[donor_ep]
                hybrid = JointPPOAgent(
                    SwappedPolicy(recipient, donor),
                    residual_scale=recipient.residual_scale,
                    safety_filter=recipient.safety_filter,
                )
                result = evaluate(hybrid, env, args.seeds, full_step, recipient_ep, donor_ep)
                rows.extend(result)
                print(f"full_step={full_step} recipient={recipient_ep} weights={donor_ep} mean_reward={np.mean([x['reward'] for x in result]):.3f}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_scene.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {
        "checkpoints": {"700": str(args.checkpoint_700), "975": str(args.checkpoint_975)},
        "seeds": args.seeds,
        "contrast_definition": "weight 975 minus weight 700, with recipient residual and step held fixed",
        "contrasts": [paired_stats(rows, recipient, full_step) for full_step in (False, True) for recipient in (700, 975)],
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary["contrasts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
