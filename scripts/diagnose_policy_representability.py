"""Basic offline representability probe for the no-physics Actor.

The equal-weight physical-direction controller supplies deterministic action
labels.  The no-physics Actor is trained by behavior cloning on teacher
trajectories from training scenes, then evaluated both on held-out labels and
closed-loop held-out scenes.  This probes imitation of this particular
controller; it does not establish representability of an optimal policy.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_random_equal_baselines import actions_from_components, load_config
from radar_rl.environment import RadarEnvironment
from radar_rl.geometry import lla_to_enu
from train_jointppo import build_agent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs" / "fw_no_physics.yaml")
    p.add_argument("--train-seeds", type=int, nargs="+", default=list(range(41001, 41017)))
    p.add_argument("--validation-seeds", type=int, nargs="+", default=list(range(41017, 41021)))
    p.add_argument("--test-seeds", type=int, nargs="+", default=list(range(42001, 42011)))
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=20261122)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "no_physics_representability")
    return p.parse_args()


def ppo_setting(config: dict, name: str, default):
    return config.get("training", {}).get("joint_ppo", {}).get(name, default)


def teacher_direction(state) -> np.ndarray:
    """Equal-weight physical direction, with no learned residual."""
    direction = state.physical_directions.mean(axis=1)
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    return np.divide(direction, np.maximum(norm, 1e-12))


def collect(config: dict, seeds: list[int], *, save_labels: bool) -> tuple[dict[str, np.ndarray], list[dict]]:
    env = RadarEnvironment(config)
    safety_cfg = ppo_setting(config, "safety", {})
    safety_filter = None
    if safety_cfg.get("enabled", False):
        from radar_rl.safety import ThreatZoneSafetyFilter
        safety_filter = ThreatZoneSafetyFilter(margin_m=float(safety_cfg.get("filter_margin_m", 1.0)))

    obs_rows, context_rows, heading_rows, step_rows = [], [], [], []
    episode_rows = []
    for scene_seed in seeds:
        state = env.reset(seed=scene_seed, joint=True)
        total_reward = 0.0
        while True:
            direction = teacher_direction(state)
            heading = np.arctan2(direction[:, 1], direction[:, 0]) / math.pi
            # The teacher requests full movement; the shared external safety
            # filter may shorten execution near the exclusion boundary.
            step_logit = np.ones(len(direction), dtype=np.float32)
            obs_rows.append(state.policy_observations.astype(np.float32).copy())
            context_rows.append(state.global_state.astype(np.float32).copy())
            heading_rows.append(heading.astype(np.float32))
            step_rows.append(step_logit)

            equal_weights = np.full((len(direction), 3), 1.0 / 3.0)
            zero_residual = np.zeros((len(direction), 2))
            actions, _ = actions_from_components(
                config, state, equal_weights, zero_residual,
                np.ones(len(direction)), safety_filter,
            )
            state, reward, terminated, truncated, _ = env.step(actions, joint=True)
            total_reward += float(reward)
            if terminated or truncated:
                break
        episode_rows.append({"scene_seed": int(scene_seed), "reward": total_reward, "steps": int(state.step_index), "terminated": bool(terminated)})

    data = {
        "observations": np.asarray(obs_rows, dtype=np.float32),
        "contexts": np.asarray(context_rows, dtype=np.float32),
        "headings": np.asarray(heading_rows, dtype=np.float32),
        "steps": np.asarray(step_rows, dtype=np.float32),
    }
    if not save_labels:
        data = {}
    return data, episode_rows


def as_tensors(data: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: torch.as_tensor(value, dtype=torch.float32, device=device) for key, value in data.items()}


def predict(actor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    obs = batch["observations"]
    empty_directions = obs.new_empty(obs.shape[0], obs.shape[1], 0)
    return actor.mean_actions(obs, empty_directions, global_context=batch["contexts"])


def imitation_metrics(actor, data: dict[str, np.ndarray], device: torch.device) -> dict[str, float]:
    batch = as_tensors(data, device)
    actor.eval()
    with torch.no_grad():
        prediction = predict(actor, batch)
        pred_angle = math.pi * prediction[..., 0]
        target_angle = math.pi * batch["headings"]
        angular_error = torch.atan2(torch.sin(pred_angle - target_angle), torch.cos(pred_angle - target_angle))
        step_error = prediction[..., 1] - batch["steps"]
        return {
            "heading_mae_deg": float(angular_error.abs().mean().item() * 180.0 / math.pi),
            "heading_median_deg": float(angular_error.abs().median().item() * 180.0 / math.pi),
            "step_logit_rmse": float(step_error.square().mean().sqrt().item()),
            "joint_action_loss": float((1.0 - torch.cos(angular_error) + 0.25 * step_error.square()).mean().item()),
        }


def batch_loss(actor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    prediction = predict(actor, batch)
    angular_error = math.pi * (prediction[..., 0] - batch["headings"])
    # Circular loss handles the equivalence of heading logits near -1 and +1.
    heading_loss = 1.0 - torch.cos(angular_error)
    step_loss = (prediction[..., 1] - batch["steps"]).square()
    return (heading_loss + 0.25 * step_loss).mean()


def train_actor(actor, train_data, validation_data, *, device, epochs, patience, learning_rate):
    train = as_tensors(train_data, device)
    validation = as_tensors(validation_data, device)
    optimizer = torch.optim.Adam(actor.parameters(), lr=learning_rate)
    best_loss = float("inf")
    best_state = None
    stale = 0
    history = []
    for epoch in range(1, epochs + 1):
        actor.train()
        optimizer.zero_grad(set_to_none=True)
        loss = batch_loss(actor, train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        optimizer.step()
        actor.eval()
        with torch.no_grad():
            val_loss = float(batch_loss(actor, validation).item())
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "validation_loss": val_loss})
        if val_loss < best_loss - 1e-7:
            best_loss = val_loss
            best_state = copy.deepcopy(actor.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        actor.load_state_dict(best_state)
    return history


@torch.no_grad()
def rollout_student(config: dict, actor, seeds: list[int], device: torch.device) -> list[dict]:
    env = RadarEnvironment(config)
    first = env.reset(seed=seeds[0], joint=True)
    agent = build_agent(config, first, str(device))
    agent.policy.actor.load_state_dict(actor.state_dict())
    agent.policy.actor.eval()
    rows = []
    for scene_seed in seeds:
        state = env.reset(seed=scene_seed, joint=True)
        total_reward = 0.0
        while True:
            actions = agent.act(state, deterministic=True)
            state, reward, terminated, truncated, _ = env.step(actions, joint=True)
            total_reward += float(reward)
            if terminated or truncated:
                break
        rows.append({"scene_seed": int(scene_seed), "reward": total_reward, "steps": int(state.step_index), "terminated": bool(terminated)})
    return rows


def summarize(rows: list[dict]) -> dict[str, float]:
    rewards = np.asarray([row["reward"] for row in rows], dtype=float)
    return {"n_scenes": int(len(rows)), "reward_mean": float(rewards.mean()), "reward_std": float(rewards.std()), "termination_rate": float(np.mean([row["terminated"] for row in rows]))}


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.patience < 1 or args.learning_rate <= 0:
        raise ValueError("epochs, patience and learning rate must be positive")
    all_seeds = args.train_seeds + args.validation_seeds + args.test_seeds
    if not args.train_seeds or not args.validation_seeds or not args.test_seeds or len(set(all_seeds)) != len(all_seeds):
        raise ValueError("train/validation/test seeds must be non-empty and mutually unique")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    config = load_config(args.config)
    if ppo_setting(config, "action_parameterization", "") != "direct_heading":
        raise ValueError("Use a direct_heading config so this probe matches the no-physics Actor.")

    train_data, teacher_train_rows = collect(config, args.train_seeds, save_labels=True)
    validation_data, teacher_validation_rows = collect(config, args.validation_seeds, save_labels=True)
    test_data, teacher_test_rows = collect(config, args.test_seeds, save_labels=True)

    env = RadarEnvironment(config)
    initial = env.reset(seed=args.train_seeds[0], joint=True)
    agent = build_agent(config, initial, str(device))
    actor = agent.policy.actor
    history = train_actor(actor, train_data, validation_data, device=device, epochs=args.epochs, patience=args.patience, learning_rate=args.learning_rate)

    train_fit = imitation_metrics(actor, train_data, device)
    validation_fit = imitation_metrics(actor, validation_data, device)
    test_fit = imitation_metrics(actor, test_data, device)
    student_test_rows = rollout_student(config, actor, args.test_seeds, device)

    report = {
        "question": "Can the current no-physics Actor imitate the equal-weight physical-direction controller?",
        "scope_limit": "This only tests imitation of this fixed controller on its induced state distribution; it does not establish representability of an optimal task policy.",
        "config": str(args.config),
        "architecture": {"hidden_dim": actor.transformer.layers[0].linear1.in_features, "layers": len(actor.transformer.layers), "heads": actor.transformer.layers[0].self_attn.num_heads, "sequence_length": 2 * actor.num_agents, "action_parameterization": actor.action_parameterization},
        "scene_seeds": {"train": args.train_seeds, "validation": args.validation_seeds, "test": args.test_seeds},
        "sample_counts": {"train": int(len(train_data["headings"])), "validation": int(len(validation_data["headings"])), "test": int(len(test_data["headings"]))},
        "fit": {"train": train_fit, "validation": validation_fit, "test": test_fit},
        "rollout": {"teacher_train": summarize(teacher_train_rows), "teacher_validation": summarize(teacher_validation_rows), "teacher_test": summarize(teacher_test_rows), "student_test": summarize(student_test_rows)},
        "episodes": {"teacher_train": teacher_train_rows, "teacher_validation": teacher_validation_rows, "teacher_test": teacher_test_rows, "student_test": student_test_rows},
        "training_history": history,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": actor.state_dict(), "config": config, "source": "behavior_cloning_equal_weight", "seed": args.seed, "note": "Mean actions fitted; standard deviation head is not supervised."}, args.output_dir / "bc_actor.pt")
    output = args.output_dir / "representability_results.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"samples train/val/test: {report['sample_counts']['train']}/{report['sample_counts']['validation']}/{report['sample_counts']['test']}")
    print("teacher test:", report["rollout"]["teacher_test"])
    print("student test:", report["rollout"]["student_test"])
    print("action fit test:", test_fit)
    print(f"results={output}")


if __name__ == "__main__":
    main()
