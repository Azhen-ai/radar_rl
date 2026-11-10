"""Measure how a deterministic JointPPO policy changes its actions by state."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar_rl.environment import RadarEnvironment
from train_jointppo import build_agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure state-conditioning of JointPPO fusion weights and residuals.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(31001, 31031)))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_agent(path: Path, device: str):
    saved = torch.load(path, map_location=device, weights_only=False)
    config = saved.get("config")
    if not isinstance(config, dict):
        raise ValueError("checkpoint has no embedded config")
    environment = RadarEnvironment(config)
    agent = build_agent(config, environment.reset(seed=0, joint=True), device)
    agent.policy.actor.load_state_dict(saved["actor"])
    agent.policy.critic.load_state_dict(saved["critic"])
    if agent.policy.safety_critic is not None:
        agent.policy.safety_critic.load_state_dict(saved["safety_critic"])
    agent.policy.actor.eval(); agent.policy.critic.eval()
    if agent.policy.safety_critic is not None:
        agent.policy.safety_critic.eval()
    return agent, environment, int(saved.get("episode", -1)) + 1


@torch.no_grad()
def rollout(agent, environment: RadarEnvironment, seed: int) -> dict:
    state = environment.reset(seed=seed, joint=True)
    target = state.target_position_enu[:2].copy()
    weights, residuals, fractions, rewards = [], [], [], []
    while True:
        actions, details = agent.act_with_details(state, deterministic=True)
        weights.append(details.weights.copy())
        residuals.append(details.residual_logits.copy())
        fractions.append((details.actions[:, 5] + 1.0) / 2.0)
        state, reward, terminated, truncated, _ = environment.step(actions, joint=True)
        rewards.append(float(reward))
        if terminated or truncated:
            break
    weights = np.asarray(weights); residuals = np.asarray(residuals); fractions = np.asarray(fractions)
    return {
        "seed": seed,
        "target_enu_xy": target.tolist(),
        "return": float(sum(rewards)),
        "steps": int(len(rewards)),
        "mean_weights": weights.mean(axis=0).tolist(),
        "weight_temporal_std": weights.std(axis=0).tolist(),
        "mean_residual_logits": residuals.mean(axis=0).tolist(),
        "mean_movement_fraction": fractions.mean(axis=0).tolist(),
    }


def main() -> None:
    args = parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must be non-empty and unique")
    agent, environment, episode = load_agent(args.checkpoint, args.device)
    scenes = [rollout(agent, environment, seed) for seed in args.seeds]
    means = np.asarray([scene["mean_weights"] for scene in scenes])
    time_stds = np.asarray([scene["weight_temporal_std"] for scene in scenes])
    residuals = np.asarray([scene["mean_residual_logits"] for scene in scenes])
    fractions = np.asarray([scene["mean_movement_fraction"] for scene in scenes])
    equal = np.full((3, 3), 1.0 / 3.0)
    aggregate = {
        "mean_weights": means.mean(axis=0).tolist(),
        "between_scene_weight_std": means.std(axis=0).tolist(),
        "mean_within_scene_weight_std": time_stds.mean(axis=0).tolist(),
        "mean_abs_weight_deviation_from_equal": float(np.abs(means - equal).mean()),
        "mean_residual_logits": residuals.mean(axis=0).tolist(),
        "between_scene_residual_std": residuals.std(axis=0).tolist(),
        "mean_movement_fraction": fractions.mean(axis=0).tolist(),
        "between_scene_fraction_std": fractions.std(axis=0).tolist(),
        "mean_return": float(np.mean([scene["return"] for scene in scenes])),
        "std_return": float(np.std([scene["return"] for scene in scenes])),
    }
    result = {"checkpoint": str(args.checkpoint), "checkpoint_episode": episode, "seeds": args.seeds, "aggregate": aggregate, "scenes": scenes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, ensure_ascii=False))


if __name__ == "__main__":
    main()
