"""Portable command-line trainer for the physics-guided JointPPO baseline."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

# Some Windows Anaconda installations load Intel OpenMP before Torch loads its
# bundled runtime.  Set this before importing either NumPy or Torch so the
# portable CLI can run in that otherwise conflicting host environment.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar_rl.agents import JointPPOAgent
from radar_rl.algorithms.JointPPO import CentralizedCritic, JointPPO, JointRolloutBuffer, JointTransformerActor
from radar_rl.environment import RadarEnvironment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the physics-guided JointPPO baseline.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--episodes", type=int, default=None, help="Override training.episodes.")
    parser.add_argument("--device", default="cpu", help="Torch device, for example cpu or cuda.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "jointppo")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint created by this script.")
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping.")
    return config


def setting(config: dict, name: str, default):
    training = config.get("training", {})
    joint_ppo = training.get("joint_ppo", {}) if isinstance(training, dict) else {}
    return joint_ppo.get(name, default) if isinstance(joint_ppo, dict) else default


def build_agent(config: dict, state, device: str) -> JointPPOAgent:
    count = len(state.detector_positions)
    observation_dim = state.policy_observations.shape[1]
    actor = JointTransformerActor(
        observation_dim,
        num_agents=count,
        hidden_dim=int(setting(config, "hidden_dim", 128)),
        num_layers=int(setting(config, "num_layers", 2)),
        num_heads=int(setting(config, "num_heads", 4)),
        dropout=float(setting(config, "dropout", 0.0)),
    )
    critic = CentralizedCritic(
        observation_dim, 6, count, global_state_dim=len(state.global_state),
        hidden_dim=int(setting(config, "critic_hidden_dim", 256)),
    )
    policy = JointPPO(
        actor, critic,
        learning_rate=float(setting(config, "learning_rate", 3e-4)),
        clip_ratio=float(setting(config, "clip_ratio", 0.2)),
        value_coef=float(setting(config, "value_coef", 0.5)),
        entropy_coef=float(setting(config, "entropy_coef", 0.01)),
        max_grad_norm=float(setting(config, "max_grad_norm", 0.5)),
        device=device,
    )
    return JointPPOAgent(policy, residual_scale=float(setting(config, "residual_scale", 0.1)))


def checkpoint(path: Path, agent: JointPPOAgent, episode: int, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "episode": episode,
        "config": config,
        "actor": agent.policy.actor.state_dict(),
        "critic": agent.policy.critic.state_dict(),
        "optimizer": agent.policy.optimizer.state_dict(),
        "residual_scale": agent.residual_scale,
    }, path)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    episodes = args.episodes if args.episodes is not None else int(config.get("training", {}).get("episodes", 100))
    if episodes <= 0:
        raise ValueError("episodes must be positive.")
    seed = int(config.get("training", {}).get("seed", 42))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu or install a CUDA Torch build.")

    env = RadarEnvironment(config)
    state = env.reset(seed=seed, joint=True)
    agent = build_agent(config, state, args.device)
    start_episode = 0
    if args.resume is not None:
        saved = torch.load(args.resume, map_location=args.device)
        agent.policy.actor.load_state_dict(saved["actor"])
        agent.policy.critic.load_state_dict(saved["critic"])
        agent.policy.optimizer.load_state_dict(saved["optimizer"])
        start_episode = int(saved["episode"]) + 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_interval = int(setting(config, "save_interval", 25))
    gamma, gae_lambda = float(setting(config, "gamma", 0.99)), float(setting(config, "gae_lambda", 0.95))
    history: list[dict] = []
    for episode in range(start_episode, episodes):
        state = env.reset(seed=seed + episode, joint=True)
        buffer = JointRolloutBuffer(gamma=gamma, gae_lambda=gae_lambda)
        total_reward = 0.0
        while True:
            actions, policy_step = agent.act_with_details(state)
            next_state, reward, terminated, truncated, _ = env.step(actions, joint=True)
            done = terminated or truncated
            buffer.add(
                state.policy_observations,
                state.physical_directions.reshape(len(actions), -1),
                policy_step.actions,
                policy_step.log_probs,
                reward,
                policy_step.value,
                done,
                global_state=state.global_state,
            )
            total_reward += reward
            state = next_state
            if done:
                break
        buffer.compute_returns_and_advantages()
        update_metrics = agent.update(
            buffer,
            epochs=int(setting(config, "update_epochs", 4)),
            minibatch_size=setting(config, "minibatch_size", None),
        )
        row = {"episode": episode, "reward": total_reward, "steps": len(buffer), **update_metrics}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if (episode + 1) % save_interval == 0 or episode + 1 == episodes:
            checkpoint(args.output_dir / "latest.pt", agent, episode, config)
            (args.output_dir / "metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
