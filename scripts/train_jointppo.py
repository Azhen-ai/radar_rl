"""Portable command-line trainer for the physics-guided JointPPO baseline."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime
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
    parser.add_argument(
        "--output-root", "--output-dir", dest="output_root", type=Path,
        default=ROOT / "runs" / "jointppo",
        help="Parent directory; each run is saved in a timestamped child directory.",
    )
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
        max_residual_std=setting(config, "max_residual_std", 1.0),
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
        target_kl=setting(config, "target_kl", 0.02),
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


def create_run_directory(output_root: Path) -> Path:
    """Create a unique, chronologically sortable directory for one run."""
    timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    candidate = output_root / timestamp
    suffix = 1
    while candidate.exists():
        candidate = output_root / f"{timestamp}-{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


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

    run_dir = create_run_directory(args.output_root)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    (run_dir / "run_metadata.json").write_text(json.dumps({
        "started_at": datetime.now().astimezone().isoformat(),
        "device": args.device,
        "seed": seed,
        "config_path": str(args.config.resolve()),
        "resume_checkpoint": None if args.resume is None else str(args.resume.resolve()),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"run_dir={run_dir}")
    save_interval = int(setting(config, "save_interval", 25))
    gamma, gae_lambda = float(setting(config, "gamma", 0.99)), float(setting(config, "gae_lambda", 0.95))
    entropy_coef_start = float(setting(config, "entropy_coef", 0.01))
    entropy_coef_final = float(setting(config, "entropy_coef_final", 0.0))
    entropy_anneal_fraction = float(setting(config, "entropy_anneal_fraction", 0.7))
    if entropy_coef_start < 0.0 or entropy_coef_final < 0.0:
        raise ValueError("entropy coefficients must be non-negative.")
    if not 0.0 < entropy_anneal_fraction <= 1.0:
        raise ValueError("entropy_anneal_fraction must be in (0, 1].")
    history: list[dict] = []
    for episode in range(start_episode, episodes):
        state = env.reset(seed=seed + episode, joint=True)
        buffer = JointRolloutBuffer(gamma=gamma, gae_lambda=gae_lambda)
        total_reward = 0.0
        detection_values, rmse_values, spoofing_values = [], [], []
        residual_std_values, residual_saturation_values, residual_abs_values, concentration_values = [], [], [], []
        clipped_steps = 0
        final_info = None
        while True:
            actions, policy_step = agent.act_with_details(state)
            next_state, reward, terminated, truncated, info = env.step(actions, joint=True)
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
            metrics = info["metrics"]
            detection_values.append(float(metrics["detection_probability"]))
            rmse_values.append(float(metrics["localization_rmse"]))
            spoofing_values.append(float(metrics["spoofing_probability"]))
            residual_saturation_values.extend((np.abs(policy_step.residual_logits) >= 0.95).ravel())
            residual_abs_values.extend(np.abs(policy_step.residual_logits).ravel())
            if policy_step.residual_std is not None:
                residual_std_values.extend(policy_step.residual_std.ravel())
            if policy_step.dirichlet_concentration is not None:
                concentration_values.extend(policy_step.dirichlet_concentration.ravel())
            clipped_steps += int(info["action_clipped"])
            final_info = info
            state = next_state
            if done:
                break
        buffer.compute_returns_and_advantages()
        progress = episode / max(episodes - 1, 1)
        anneal_progress = min(progress / entropy_anneal_fraction, 1.0)
        agent.policy.set_entropy_coef(entropy_coef_start + anneal_progress * (entropy_coef_final - entropy_coef_start))
        update_metrics = agent.update(
            buffer,
            epochs=int(setting(config, "update_epochs", 4)),
            minibatch_size=setting(config, "minibatch_size", None),
        )
        row = {
            "episode": episode,
            "reward": total_reward,
            "steps": len(buffer),
            "mean_detection_probability": float(np.mean(detection_values)),
            "final_detection_probability": detection_values[-1],
            "mean_localization_rmse": float(np.mean(rmse_values)),
            "final_localization_rmse": rmse_values[-1],
            "mean_spoofing_probability": float(np.mean(spoofing_values)),
            "final_spoofing_probability": spoofing_values[-1],
            "action_clipped_rate": clipped_steps / len(buffer),
            "mean_residual_std": None if not residual_std_values else float(np.mean(residual_std_values)),
            "p95_residual_std": None if not residual_std_values else float(np.percentile(residual_std_values, 95)),
            "max_residual_std": None if not residual_std_values else float(np.max(residual_std_values)),
            "residual_saturation_rate": float(np.mean(residual_saturation_values)),
            "mean_abs_squashed_residual": float(np.mean(residual_abs_values)),
            "mean_dirichlet_concentration": None if not concentration_values else float(np.mean(concentration_values)),
            "min_dirichlet_concentration": None if not concentration_values else float(np.min(concentration_values)),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "violated_constraints": final_info["violated_constraints"],
            "constraint_violations": final_info["constraint_violations"],
            "terminal_penalty": final_info["terminal_penalty"],
            **update_metrics,
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if (episode + 1) % save_interval == 0 or episode + 1 == episodes:
            checkpoint(run_dir / "latest.pt", agent, episode, config)
            (run_dir / "metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
