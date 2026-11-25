"""Evaluate a BC actor's exploration and fit a frozen-actor Monte Carlo critic."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from train_jointppo import build_agent, load_config, setting
from radar_rl.environment import RadarEnvironment


def rollout(agent, config, seeds, stochastic, sample_seed):
    env = RadarEnvironment(config)
    episodes, obs, contexts, targets, differences = [], [], [], [], []
    gamma = float(setting(config, "gamma", 0.99))
    for index, seed in enumerate(seeds):
        torch.manual_seed(sample_seed + index)
        state = env.reset(seed=seed, joint=True)
        trajectory, rewards = [], []
        while True:
            if stochastic:
                _, mean_step = agent.act_with_details(state, deterministic=True)
            actions, step = agent.act_with_details(state, deterministic=not stochastic)
            if stochastic:
                delta = np.pi * (step.actions[:, 0] - mean_step.actions[:, 0])
                differences.extend(np.abs(np.arctan2(np.sin(delta), np.cos(delta))) * 180 / np.pi)
            trajectory.append((state.policy_observations.copy(), state.global_state.copy()))
            state, reward, terminated, truncated, _ = env.step(actions, joint=True)
            rewards.append(float(reward))
            if terminated or truncated:
                break
        ret = 0.0
        returns = []
        for reward in reversed(rewards):
            ret = reward + gamma * ret
            returns.append(ret)
        for (o, c), value in zip(trajectory, reversed(returns)):
            obs.append(o); contexts.append(c); targets.append(value)
        episodes.append({"seed": seed, "reward": float(sum(rewards)), "steps": len(rewards), "terminated": bool(terminated)})
    data = (np.asarray(obs, dtype=np.float32), np.asarray(contexts, dtype=np.float32), np.asarray(targets, dtype=np.float32))
    summary = {"episodes": episodes, "mean_reward": float(np.mean([e["reward"] for e in episodes])), "heading_sample_deviation_mean_deg": float(np.mean(differences)) if differences else None}
    return data, summary


def tensors(data, device):
    return tuple(torch.as_tensor(x, device=device) for x in data)


def loss(critic, data):
    obs, context, target = data
    directions = obs.new_empty(obs.shape[0], obs.shape[1], 0)
    return (critic(obs, directions, context).reshape(-1) - target).square().mean()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", type=Path, required=True)
    p.add_argument("--config", type=Path, default=Path("configs/fw_no_physics_bc_ppo.yaml"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--train-seeds", type=int, nargs="+", default=list(range(51001, 51031)))
    p.add_argument("--validation-seeds", type=int, nargs="+", default=list(range(51101, 51111)))
    p.add_argument("--test-seeds", type=int, nargs="+", default=list(range(51201, 51211)))
    p.add_argument("--sample-seed", type=int, default=20261125)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--output-dir", type=Path, default=Path("reports/bc_initialization"))
    a = p.parse_args()
    all_seeds = a.train_seeds + a.validation_seeds + a.test_seeds
    if not all((a.train_seeds, a.validation_seeds, a.test_seeds)) or len(set(all_seeds)) != len(all_seeds) or min(a.epochs, a.patience) < 1:
        raise ValueError("Provide disjoint nonempty scene seed sets and positive epochs/patience")
    torch.set_num_threads(1)
    torch.manual_seed(a.sample_seed)
    config = load_config(a.config)
    saved = torch.load(a.actor, map_location=a.device)
    for key in ("input_layout", "physics_observations", "input_scaling", "actor_architecture", "actor_global_context_dim", "action_parameterization", "hidden_dim", "num_layers", "num_heads"):
        if setting(saved["config"], key, None) != setting(config, key, None):
            raise ValueError(f"Actor configuration mismatch: {key}")
    env = RadarEnvironment(config)
    agent = build_agent(config, env.reset(seed=a.train_seeds[0], joint=True), a.device)
    agent.policy.actor.load_state_dict(saved["actor"], strict=True)
    agent.policy.actor.eval()
    with torch.no_grad():
        _, deterministic = rollout(agent, config, a.test_seeds, False, a.sample_seed)
        _, stochastic = rollout(agent, config, a.test_seeds, True, a.sample_seed)
        train, _ = rollout(agent, config, a.train_seeds, True, a.sample_seed + 10000)
        validation, _ = rollout(agent, config, a.validation_seeds, True, a.sample_seed + 20000)
    train, validation = tensors(train, a.device), tensors(validation, a.device)
    critic = agent.policy.critic
    with torch.no_grad():
        before = {"train_mse": loss(critic, train).item(), "validation_mse": loss(critic, validation).item()}
    optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4)
    best, best_state, stale, history = float("inf"), None, 0, []
    for epoch in range(a.epochs):
        optimizer.zero_grad(set_to_none=True)
        objective = loss(critic, train)
        objective.backward()
        optimizer.step()
        with torch.no_grad():
            val = loss(critic, validation).item()
        history.append({"epoch": epoch + 1, "train_mse": objective.item(), "validation_mse": val})
        if val < best:
            best, best_state, stale = val, copy.deepcopy(critic.state_dict()), 0
        else:
            stale += 1
            if stale >= a.patience:
                break
    critic.load_state_dict(best_state)
    with torch.no_grad():
        after = {"train_mse": loss(critic, train).item(), "validation_mse": loss(critic, validation).item()}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(a.actor.read_bytes()).hexdigest()
    torch.save({"critic": critic.state_dict(), "actor_sha256": digest, "config": config}, a.output_dir / "pretrained_critic.pt")
    report = {"actor_sha256": digest, "test_deterministic": deterministic, "test_stochastic": stochastic, "critic_before": before, "critic_after": after, "train_seeds": a.train_seeds, "validation_seeds": a.validation_seeds, "test_seeds": a.test_seeds, "sample_seed": a.sample_seed, "critic_target": "discounted Monte Carlo return; terminal and time-limit treated as episode end", "training_history": history}
    (a.output_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("critic_before", "critic_after")}, indent=2))
    print("deterministic reward", deterministic["mean_reward"], "stochastic reward", stochastic["mean_reward"])


if __name__ == "__main__":
    main()
