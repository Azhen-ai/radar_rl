"""Paired counterfactual sensitivity of a trained actor to observations/directions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze_policy_conditioning import load_agent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[31001, 31002, 31003, 31004])
    parser.add_argument("--states-per-seed", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def direction(actions, directions, scale):
    physical = directions.reshape(*directions.shape[:2], 3, 2)
    vector = (actions[..., :3, None] * physical).sum(axis=-2) + scale * actions[..., 3:5]
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.divide(vector, norm, out=np.zeros_like(vector), where=norm > 1e-12)


def delta(a, b):
    return np.linalg.norm(a - b, axis=-1)


def summary(values):
    values = np.asarray(values, dtype=float).ravel()
    return {"mean": float(values.mean()), "median": float(np.median(values)), "p95": float(np.percentile(values, 95))}


@torch.no_grad()
def main():
    args = parse_args()
    if args.states_per_seed < 1 or len(args.seeds) < 2:
        raise ValueError("Need at least one state per seed and two seeds.")
    agent, env, episode = load_agent(args.checkpoint, args.device)
    samples = []
    for seed in args.seeds:
        state = env.reset(seed=seed, joint=True)
        for _ in range(args.states_per_seed):
            samples.append((state.policy_observations.copy(), state.physical_directions.reshape(len(state.detector_positions), -1).copy(), state.global_state.copy(), None if state.task_weights is None else state.task_weights.copy(), seed))
            moves = agent.act(state, deterministic=True)
            state, _, terminated, truncated, _ = env.step(moves, joint=True)
            if terminated or truncated:
                break
    observations = np.stack([s[0] for s in samples])
    directions = np.stack([s[1] for s in samples])
    contexts = np.stack([s[2] for s in samples])
    task_weights = None if samples[0][3] is None else np.stack([s[3] for s in samples])
    # Pair each state with a state from a different seed, preferring the same time index.
    indices = np.arange(len(samples))
    by_seed = {seed: indices[[s[4] == seed for s in samples]] for seed in args.seeds}
    paired = np.empty(len(samples), dtype=int)
    for seed_index, seed in enumerate(args.seeds):
        other = by_seed[args.seeds[(seed_index + 1) % len(args.seeds)]]
        for local_index, sample_index in enumerate(by_seed[seed]):
            paired[sample_index] = other[min(local_index, len(other) - 1)]
    actor = agent.policy.actor
    device = args.device
    def infer(obs, dirs):
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device)
        dirs_t = torch.as_tensor(dirs, dtype=torch.float32, device=device)
        kwargs = {}
        if task_weights is not None:
            kwargs["task_weights"] = torch.as_tensor(task_weights, dtype=torch.float32, device=device)
        if actor.global_context_dim:
            kwargs["global_context"] = torch.as_tensor(contexts, dtype=torch.float32, device=device)
        return actor.mean_actions(obs_t, dirs_t, **kwargs).cpu().numpy()
    baseline = infer(observations, directions)
    obs_swap = infer(observations[paired], directions)
    dir_swap = infer(observations, directions[paired])
    scale = agent.residual_scale
    base_heading = direction(baseline, directions, scale)
    results = {
        "checkpoint": str(args.checkpoint), "checkpoint_episode": episode,
        "seeds": args.seeds, "states": len(samples),
        "pairing": "different seed, nearest same time index",
        "metric": "per-agent L2 difference, aggregated across states and agents",
        "observation_swap_directions_fixed": {
            "observation_l2": summary(delta(observations, observations[paired])),
            "weights": summary(delta(baseline[..., :3], obs_swap[..., :3])),
            "residual_mean": summary(delta(baseline[..., 3:5], obs_swap[..., 3:5])),
            "heading": summary(delta(base_heading, direction(obs_swap, directions, scale))),
        },
        "direction_swap_observations_fixed": {
            "direction_l2": summary(delta(directions, directions[paired])),
            "weights": summary(delta(baseline[..., :3], dir_swap[..., :3])),
            "residual_mean": summary(delta(baseline[..., 3:5], dir_swap[..., 3:5])),
            "heading_total": summary(delta(base_heading, direction(dir_swap, directions[paired], scale))),
            "heading_geometry_only": summary(delta(base_heading, direction(baseline, directions[paired], scale))),
            "heading_policy_only": summary(delta(direction(baseline, directions[paired], scale), direction(dir_swap, directions[paired], scale))),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
