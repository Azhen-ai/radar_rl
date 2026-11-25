"""Portable command-line trainer for the physics-guided JointPPO baseline."""

from __future__ import annotations

import argparse
import copy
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
from radar_rl.algorithms.JointPPO import CentralizedCritic, JointPPO, JointRolloutBuffer, JointTransformerActor, SafetyCritic
from radar_rl.environment import RadarEnvironment
from radar_rl.safety import ThreatZoneSafetyFilter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the physics-guided JointPPO baseline.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--episodes", type=int, default=None, help="Override training.episodes.")
    parser.add_argument("--device", default="cuda", help="Torch device, for example cuda or cpu.")
    parser.add_argument(
        "--output-root", "--output-dir", dest="output_root", type=Path,
        default=ROOT / "runs" / "jointppo",
        help="Parent directory; each run is saved in a timestamped child directory.",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint created by this script.")
    parser.add_argument("--init-actor", type=Path, default=None, help="Initialize Actor only from a behavior cloning checkpoint; critics and optimizer start fresh.")
    parser.add_argument("--init-critic", type=Path, default=None, help="Load a critic pretrained for the given initial actor.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Training seeds; defaults to training.seeds or training.seed.")
    return parser.parse_args()


def load_config(path: Path, _seen: set[Path] | None = None) -> dict:
    path = path.resolve()
    seen = set() if _seen is None else _seen
    if path in seen:
        raise ValueError(f"cyclic config inheritance involving {path}")
    seen.add(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping.")
    parent = config.pop("extends", None)
    if parent is None:
        return config
    if not isinstance(parent, str) or not parent:
        raise ValueError("extends must be a non-empty relative YAML path.")
    parent_path = (path.parent / parent).resolve()
    if parent_path.parent != path.parent:
        raise ValueError("extends must refer to a YAML file in the same config directory.")
    return _merge_mapping(load_config(parent_path, seen), config)


def setting(config: dict, name: str, default):
    training = config.get("training", {})
    joint_ppo = training.get("joint_ppo", {}) if isinstance(training, dict) else {}
    return joint_ppo.get(name, default) if isinstance(joint_ppo, dict) else default


def safety_setting(config: dict, name: str, default):
    safety = setting(config, "safety", {})
    return safety.get(name, default) if isinstance(safety, dict) else default


def build_agent(config: dict, state, device: str) -> JointPPOAgent:
    count = len(state.detector_positions)
    observation_dim = state.policy_observations.shape[1]
    action_parameterization = str(setting(config, "action_parameterization", "physical_fusion"))
    physical_direction_dim = 0 if action_parameterization in {"direct", "direct_heading"} else 6
    context_setting = setting(config, "actor_global_context_dim", 0)
    actor_context_dim = len(state.global_state) if context_setting == "auto" else int(context_setting)
    actor = JointTransformerActor(
        observation_dim,
        num_agents=count,
        hidden_dim=int(setting(config, "hidden_dim", 128)),
        num_layers=int(setting(config, "num_layers", 2)),
        num_heads=int(setting(config, "num_heads", 4)),
        dropout=float(setting(config, "dropout", 0.0)),
        min_residual_std=float(setting(config, "min_residual_std", 0.05)),
        max_residual_std=setting(config, "max_residual_std", 1.0),
        task_cross_attention=bool(config.get("task_cross_attention", {}).get("enabled", False)),
        task_attention_heads=config.get("task_cross_attention", {}).get("num_heads"),
        architecture=str(setting(config, "actor_architecture", "additive_previous_action")),
        global_context_dim=actor_context_dim,
        action_parameterization=action_parameterization,
    )
    critic = CentralizedCritic(
        observation_dim, physical_direction_dim, count, global_state_dim=len(state.global_state),
        hidden_dim=int(setting(config, "critic_hidden_dim", 256)),
    )
    safety_enabled = bool(safety_setting(config, "enabled", False))
    safety_critic = None
    if safety_enabled:
        safety_critic = SafetyCritic(
            observation_dim, physical_direction_dim, actor.action_dim, count, global_state_dim=len(state.global_state),
            hidden_dim=int(safety_setting(config, "critic_hidden_dim", 128)),
        )
    policy = JointPPO(
        actor, critic,
        learning_rate=float(setting(config, "learning_rate", 3e-4)),
        clip_ratio=float(setting(config, "clip_ratio", 0.2)),
        value_coef=float(setting(config, "value_coef", 0.5)),
        entropy_coef=float(setting(config, "entropy_coef", 0.01)),
        residual_entropy_coef=float(setting(config, "residual_entropy_coef", setting(config, "entropy_coef", 0.01))),
        residual_std_target=setting(config, "residual_std_target", None),
        residual_std_penalty=float(setting(config, "residual_std_penalty", 0.0)),
        safety_critic=safety_critic,
        safety_threshold=float(safety_setting(config, "risk_threshold", 0.1)),
        safety_loss_coef=float(safety_setting(config, "loss_coef", 0.0)),
        intervention_loss_coef=float(safety_setting(config, "intervention_loss_coef", 0.0)),
        max_grad_norm=float(setting(config, "max_grad_norm", 0.5)),
        target_kl=setting(config, "target_kl", 0.02),
        ppo_gradient_diagnostics=bool(setting(config, "ppo_gradient_diagnostics", False)),
        device=device,
    )
    safety_filter = None
    if safety_enabled:
        safety_filter = ThreatZoneSafetyFilter(margin_m=float(safety_setting(config, "filter_margin_m", 1.0)))
    return JointPPOAgent(policy, residual_scale=float(setting(config, "residual_scale", 0.1)), safety_filter=safety_filter)


def checkpoint(path: Path, agent: JointPPOAgent, episode: int, config: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "episode": episode,
        "config": config,
        "actor": agent.policy.actor.state_dict(),
        "critic": agent.policy.critic.state_dict(),
        "optimizer": agent.policy.optimizer.state_dict(),
        "residual_scale": agent.residual_scale,
        "safety_critic": None if agent.policy.safety_critic is None else agent.policy.safety_critic.state_dict(),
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


def _merge_mapping(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for name, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(name), dict):
            result[name] = _merge_mapping(result[name], value)
        else:
            result[name] = copy.deepcopy(value)
    return result


def _mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {"mean": float(array.mean()), "std": float(array.std(ddof=0))}


def evaluate_agent(agent: JointPPOAgent, config: dict, seeds: list[int]) -> dict:
    """Evaluate a checkpoint on a fixed seed list without collecting rollouts."""
    if not seeds:
        raise ValueError("evaluation seed list must not be empty.")
    env = RadarEnvironment(config)
    episodes = []
    for seed in seeds:
        state = env.reset(seed=int(seed), joint=True)
        total_reward = 0.0
        detections, rmses, spoofing = [], [], []
        reward_components = {name: [] for name in ("detection", "localization", "spoofing")}
        reward_weights = {name: [] for name in ("detection", "localization", "spoofing")}
        reward_gaps = {name: [] for name in ("detection", "localization", "spoofing")}
        violations: dict[str, int] = {}
        violation_steps: dict[str, int] = {}
        while True:
            actions, _ = agent.act_with_details(state, deterministic=True)
            state, reward, terminated, truncated, info = env.step(actions, joint=True)
            total_reward += reward
            metrics = info["metrics"]
            detections.append(float(metrics["detection_probability"]))
            rmses.append(float(metrics["localization_rmse"]))
            spoofing.append(float(metrics["spoofing_probability"]))
            diagnostics = info.get("reward_diagnostics")
            if diagnostics is not None:
                for name in reward_components:
                    reward_components[name].append(float(diagnostics["components"][name]))
                    reward_weights[name].append(float(diagnostics["weights"][name]))
                    reward_gaps[name].append(float(diagnostics["gaps"][name]))
            for name in info["violated_constraints"]:
                violations[name] = violations.get(name, 0) + 1
                violation_steps[name] = violation_steps.get(name, 0) + 1
            if terminated or truncated:
                break
        episodes.append({
            "seed": int(seed), "reward": total_reward, "steps": len(detections),
            "mean_detection_probability": float(np.mean(detections)),
            "mean_localization_rmse": float(np.mean(rmses)),
            "mean_spoofing_probability": float(np.mean(spoofing)),
            **{f"mean_reward_component_{name}": float(np.mean(values)) for name, values in reward_components.items()},
            **{f"mean_reward_weight_{name}": float(np.mean(values)) for name, values in reward_weights.items()},
            **{f"mean_task_gap_{name}": float(np.mean(values)) for name, values in reward_gaps.items()},
            "mean_max_task_gap": float(np.mean(np.max(np.column_stack([reward_gaps[name] for name in reward_gaps]), axis=1))),
            "terminated": bool(terminated), "constraint_violations": violations,
            "constraint_violation_steps": violation_steps,
        })
    aggregate = {
        "mean_reward": _mean_std([row["reward"] for row in episodes]),
        "mean_steps": _mean_std([row["steps"] for row in episodes]),
        "mean_detection_probability": _mean_std([row["mean_detection_probability"] for row in episodes]),
        "mean_localization_rmse": _mean_std([row["mean_localization_rmse"] for row in episodes]),
        "mean_spoofing_probability": _mean_std([row["mean_spoofing_probability"] for row in episodes]),
        "termination_rate": float(np.mean([row["terminated"] for row in episodes])),
    }
    # These are diagnostics rather than checkpoint-selection metrics.  Keeping
    # them alongside the task outcomes makes an adaptive-reward run auditable
    # without changing the fixed validation protocol inherited from baseline.
    for name in ("detection", "localization", "spoofing"):
        aggregate[f"mean_reward_component_{name}"] = _mean_std(
            [row[f"mean_reward_component_{name}"] for row in episodes]
        )
        aggregate[f"mean_reward_weight_{name}"] = _mean_std(
            [row[f"mean_reward_weight_{name}"] for row in episodes]
        )
        aggregate[f"mean_task_gap_{name}"] = _mean_std(
            [row[f"mean_task_gap_{name}"] for row in episodes]
        )
    aggregate["mean_max_task_gap"] = _mean_std([row["mean_max_task_gap"] for row in episodes])
    names = sorted({name for row in episodes for name in row["constraint_violations"]})
    aggregate["constraint_violation_rate"] = {
        name: float(np.mean([name in row["constraint_violations"] for row in episodes])) for name in names
    }
    aggregate["constraint_violation_step_rate"] = {
        name: float(sum(row["constraint_violation_steps"].get(name, 0) for row in episodes) / max(sum(row["steps"] for row in episodes), 1))
        for name in names
    }
    # Preserve the safety metric even when this fixed set happens to have zero violations.
    aggregate["constraint_violation_rate"].setdefault("outside_threat_zone", 0.0)
    aggregate["constraint_violation_step_rate"].setdefault("outside_threat_zone", 0.0)
    return {"seeds": [int(seed) for seed in seeds], "episodes": episodes, "aggregate": aggregate}


def _selection_value(validation: dict, metric: str) -> float:
    value = validation["aggregate"].get(metric)
    if isinstance(value, dict):
        value = value.get("mean")
    if not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"validation.selection_metric={metric!r} is not a finite aggregate metric.")
    return float(value)


def _evaluate_checkpoint(agent: JointPPOAgent, config: dict, validation_config: dict) -> dict:
    id_seeds = validation_config.get("id_seeds", [])
    ood_seeds = validation_config.get("ood_seeds", [])
    if not isinstance(id_seeds, list) or not isinstance(ood_seeds, list):
        raise ValueError("training.validation id_seeds and ood_seeds must be lists.")
    ood_override = validation_config.get("ood_environment", {})
    if not isinstance(ood_override, dict):
        raise ValueError("training.validation.ood_environment must be a mapping.")
    ood_config = _merge_mapping(config, {"environment": ood_override})
    return {"id": evaluate_agent(agent, config, id_seeds), "ood": evaluate_agent(agent, ood_config, ood_seeds)}


def run_training(args: argparse.Namespace, config: dict, seed: int) -> dict:
    init_actor = getattr(args, "init_actor", None)
    init_critic = getattr(args, "init_critic", None)
    episodes = args.episodes if args.episodes is not None else int(config.get("training", {}).get("episodes", 100))
    if episodes <= 0:
        raise ValueError("episodes must be positive.")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable. Use --device cpu or install a CUDA Torch build.")

    env = RadarEnvironment(config)
    state = env.reset(seed=seed, joint=True)
    agent = build_agent(config, state, args.device)
    start_episode = 0
    if init_actor is not None:
        saved_actor = torch.load(init_actor, map_location=args.device)
        source_config = saved_actor.get("config")
        if not isinstance(source_config, dict):
            raise ValueError("Actor initialization requires the source configuration.")
        for key in ("input_layout", "physics_observations", "input_scaling", "actor_architecture", "actor_global_context_dim", "action_parameterization", "hidden_dim", "num_layers", "num_heads"):
            if setting(source_config, key, None) != setting(config, key, None):
                raise ValueError(f"Actor initialization configuration mismatch: {key}")
        agent.policy.actor.load_state_dict(saved_actor["actor"], strict=True)
    if init_critic is not None:
        if init_actor is None or args.resume is not None:
            raise ValueError("--init-critic requires --init-actor and cannot be combined with --resume")
        import hashlib
        saved_critic = torch.load(init_critic, map_location=args.device)
        if saved_critic.get("actor_sha256") != hashlib.sha256(init_actor.read_bytes()).hexdigest():
            raise ValueError("Critic was pretrained for a different actor checkpoint")
        agent.policy.critic.load_state_dict(saved_critic["critic"], strict=True)
    if args.resume is not None:
        saved = torch.load(args.resume, map_location=args.device)
        agent.policy.actor.load_state_dict(saved["actor"])
        agent.policy.critic.load_state_dict(saved["critic"])
        if agent.policy.safety_critic is not None:
            if saved.get("safety_critic") is None:
                raise ValueError("cannot resume a pre-safety checkpoint while safety.enabled is true.")
            agent.policy.safety_critic.load_state_dict(saved["safety_critic"])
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
        "initial_actor_checkpoint": None if init_actor is None else str(init_actor.resolve()),
        "initial_critic_checkpoint": None if init_critic is None else str(init_critic.resolve()),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"run_dir={run_dir}")
    if init_actor is not None:
        checkpoint(run_dir / "checkpoints" / "episode_000000.pt", agent, -1, config)
    save_interval = int(setting(config, "save_interval", 25))
    gamma, gae_lambda = float(setting(config, "gamma", 0.99)), float(setting(config, "gae_lambda", 0.95))
    entropy_coef_start = float(setting(config, "entropy_coef", 0.01))
    entropy_coef_final = float(setting(config, "entropy_coef_final", 0.0))
    residual_entropy_coef_start = float(setting(config, "residual_entropy_coef", entropy_coef_start))
    residual_entropy_coef_final = float(setting(config, "residual_entropy_coef_final", 0.0))
    entropy_anneal_fraction = float(setting(config, "entropy_anneal_fraction", 0.7))
    if min(entropy_coef_start, entropy_coef_final, residual_entropy_coef_start, residual_entropy_coef_final) < 0.0:
        raise ValueError("entropy coefficients must be non-negative.")
    if not 0.0 < entropy_anneal_fraction <= 1.0:
        raise ValueError("entropy_anneal_fraction must be in (0, 1].")
    rollout_episodes = int(setting(config, "rollout_episodes", 1))
    if rollout_episodes <= 0:
        raise ValueError("rollout_episodes must be positive.")
    history: list[dict] = []
    validation_config = config.get("training", {}).get("validation", {})
    if not isinstance(validation_config, dict):
        raise ValueError("training.validation must be a mapping.")
    selection_metric = str(validation_config.get("selection_metric", "mean_reward"))
    selection_mode = str(validation_config.get("selection_mode", "max"))
    if selection_mode not in {"max", "min"}:
        raise ValueError("training.validation.selection_mode must be 'max' or 'min'.")
    best_value = -np.inf if selection_mode == "max" else np.inf
    validation_history: list[dict] = []
    buffer = JointRolloutBuffer(gamma=gamma, gae_lambda=gae_lambda)
    batch_episode_count = 0
    for episode in range(start_episode, episodes):
        state = env.reset(seed=seed + episode, joint=True)
        total_reward = 0.0
        detection_values, rmse_values, spoofing_values = [], [], []
        reward_component_values = {name: [] for name in ("detection", "localization", "spoofing")}
        reward_weight_values = {name: [] for name in ("detection", "localization", "spoofing")}
        reward_gap_values = {name: [] for name in ("detection", "localization", "spoofing")}
        residual_std_values, residual_saturation_values, residual_abs_values, concentration_values = [], [], [], []
        intervention_values, correction_values, violation_values, threat_violation_values = [], [], [], []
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
                task_weights=state.task_weights,
                safe_action=policy_step.safe_actions,
                intervention=policy_step.intervention,
                correction_m=policy_step.correction_m,
            )
            total_reward += reward
            metrics = info["metrics"]
            detection_values.append(float(metrics["detection_probability"]))
            rmse_values.append(float(metrics["localization_rmse"]))
            spoofing_values.append(float(metrics["spoofing_probability"]))
            diagnostics = info.get("reward_diagnostics")
            if diagnostics is not None:
                for name in reward_component_values:
                    reward_component_values[name].append(float(diagnostics["components"][name]))
                    reward_weight_values[name].append(float(diagnostics["weights"][name]))
                    reward_gap_values[name].append(float(diagnostics["gaps"][name]))
            residual_saturation_values.extend((np.abs(policy_step.residual_logits) >= 0.95).ravel())
            residual_abs_values.extend(np.abs(policy_step.residual_logits).ravel())
            if policy_step.residual_std is not None:
                residual_std_values.extend(policy_step.residual_std.ravel())
            if policy_step.dirichlet_concentration is not None:
                concentration_values.extend(policy_step.dirichlet_concentration.ravel())
            clipped_steps += int(info["action_clipped"])
            intervention_values.append(float(policy_step.intervention))
            correction_values.append(float(policy_step.correction_m))
            violation_values.append(float(info["constraint_violations"] > 0))
            threat_violation_values.append(float("outside_threat_zone" in info["violated_constraints"]))
            final_info = info
            state = next_state
            if done:
                break
        batch_episode_count += 1
        checkpoint_due = (episode + 1) % save_interval == 0 or episode + 1 == episodes
        # A checkpoint must always correspond to a policy that consumed every
        # rollout preceding it.  With the default five-episode batch this also
        # aligns exactly with the 25-episode checkpoint interval.
        should_update = batch_episode_count >= rollout_episodes or checkpoint_due
        update_metrics = {}
        update_batch_steps = 0
        if should_update:
            buffer.compute_returns_and_advantages()
            buffer.compute_safety_labels(horizon=int(safety_setting(config, "risk_horizon_steps", 1)))
            progress = episode / max(episodes - 1, 1)
            anneal_progress = min(progress / entropy_anneal_fraction, 1.0)
            agent.policy.set_entropy_coefficients(
                entropy_coef_start + anneal_progress * (entropy_coef_final - entropy_coef_start),
                residual_entropy_coef_start + anneal_progress * (residual_entropy_coef_final - residual_entropy_coef_start),
            )
            update_batch_steps = len(buffer)
            update_metrics = agent.update(
                buffer,
                epochs=int(setting(config, "update_epochs", 4)),
                minibatch_size=setting(config, "minibatch_size", None),
            )
        row = {
            "episode": episode,
            "reward": total_reward,
            "steps": len(detection_values),
            "mean_detection_probability": float(np.mean(detection_values)),
            "final_detection_probability": detection_values[-1],
            "mean_localization_rmse": float(np.mean(rmse_values)),
            "final_localization_rmse": rmse_values[-1],
            "mean_spoofing_probability": float(np.mean(spoofing_values)),
            "final_spoofing_probability": spoofing_values[-1],
            **{f"mean_reward_component_{name}": float(np.mean(values)) for name, values in reward_component_values.items()},
            **{f"mean_reward_weight_{name}": float(np.mean(values)) for name, values in reward_weight_values.items()},
            **{f"mean_task_gap_{name}": float(np.mean(values)) for name, values in reward_gap_values.items()},
            "mean_max_task_gap": float(np.mean(np.max(np.column_stack([reward_gap_values[name] for name in reward_gap_values]), axis=1))),
            "action_clipped_rate": clipped_steps / len(detection_values),
            "violation_rate": float(np.mean(violation_values)),
            "outside_threat_zone_rate": float(np.mean(threat_violation_values)),
            "intervention_rate": float(np.mean(intervention_values)),
            "mean_correction_m": float(np.mean(correction_values)),
            "mean_correction_m_when_intervened": float(np.mean([value for value, active in zip(correction_values, intervention_values) if active])) if any(intervention_values) else 0.0,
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
            "update_applied": bool(should_update),
            "update_batch_episodes": batch_episode_count if should_update else 0,
            "update_batch_steps": update_batch_steps,
            **update_metrics,
        }
        if agent.policy.actor.direct_action:
            direction_name = "heading" if agent.policy.actor.heading_action else "raw_direction"
            for old, new in (
                ("mean_residual_std", f"mean_{direction_name}_std"),
                ("p95_residual_std", f"p95_{direction_name}_std"),
                ("max_residual_std", f"max_{direction_name}_std"),
                ("residual_saturation_rate", f"{direction_name}_saturation_rate"),
                ("mean_abs_squashed_residual", "mean_abs_heading_logit" if agent.policy.actor.heading_action else "mean_abs_raw_direction"),
            ):
                row[new] = row.pop(old)
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if should_update:
            buffer.clear()
            batch_episode_count = 0
        if checkpoint_due:
            checkpoint_path = run_dir / "checkpoints" / f"episode_{episode + 1:06d}.pt"
            checkpoint(checkpoint_path, agent, episode, config)
            checkpoint(run_dir / "latest.pt", agent, episode, config)
            (run_dir / "metrics.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
            validation = _evaluate_checkpoint(agent, config, validation_config)
            selected_value = _selection_value(validation["id"], selection_metric)
            validation_row = {"episode": episode, "checkpoint": checkpoint_path.name, "selection_metric": selection_metric, "selection_value": selected_value, **validation}
            validation_history.append(validation_row)
            is_better = selected_value > best_value if selection_mode == "max" else selected_value < best_value
            if is_better:
                best_value = selected_value
                checkpoint(run_dir / "best.pt", agent, episode, config)
                validation_row["is_best"] = True
            else:
                validation_row["is_best"] = False
            (run_dir / "validation.json").write_text(json.dumps(validation_history, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"seed": seed, "run_dir": str(run_dir), "best_selection_value": float(best_value), "final_validation": validation_history[-1]}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    training_config = config.get("training", {})
    configured_seeds = training_config.get("seeds", [training_config.get("seed", 42)])
    seeds = args.seeds if args.seeds is not None else configured_seeds
    if not isinstance(seeds, list) or not seeds:
        raise ValueError("training.seeds must be a non-empty list of integers.")
    if args.resume is not None and len(seeds) != 1:
        raise ValueError("--resume requires exactly one training seed.")
    if args.resume is not None and args.init_actor is not None:
        raise ValueError("--resume and --init-actor are mutually exclusive.")
    summaries = [run_training(args, config, int(seed)) for seed in seeds]
    if len(summaries) > 1:
        metrics = ("mean_reward", "mean_detection_probability", "mean_localization_rmse", "mean_spoofing_probability", "termination_rate")
        report = {"training_seeds": [row["seed"] for row in summaries], "runs": summaries, "final_validation": {}}
        for split in ("id", "ood"):
            report["final_validation"][split] = {
                metric: _mean_std([row["final_validation"][split]["aggregate"][metric]["mean"] if isinstance(row["final_validation"][split]["aggregate"][metric], dict) else row["final_validation"][split]["aggregate"][metric] for row in summaries])
                for metric in metrics
            }
        args.output_root.mkdir(parents=True, exist_ok=True)
        (args.output_root / "multi_seed_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
