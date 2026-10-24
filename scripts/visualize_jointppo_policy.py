"""Portable single-checkpoint Test-ID rollout with trajectory visualisation.

The checkpoint is self-describing: its embedded training config reconstructs
the compatible Actor/Critic variant (FW, AW, context, or cross-attention).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Must precede NumPy/Torch imports on some Windows Anaconda installations.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar_rl.environment import RadarEnvironment
from radar_rl.geometry import lla_to_enu
from train_jointppo import build_agent, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test one JointPPO checkpoint and visualise its deterministic trajectory.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt, latest.pt, or episode_*.pt.")
    parser.add_argument("--seed", type=int, default=30001, help="Fixed Test-ID environment seed (default: 30001).")
    parser.add_argument("--device", default="cpu", help="Torch device used for inference.")
    parser.add_argument("--config", type=Path, default=None, help="Fallback YAML if the checkpoint lacks its config snapshot.")
    parser.add_argument("--stochastic", action="store_true", help="Sample policy actions instead of deterministic means.")
    parser.add_argument("--max-steps", type=int, default=None, help="Temporary Test-ID horizon override; does not modify the checkpoint or YAML.")
    parser.add_argument("--label", default=None, help="Optional readable label used in the output filenames and plot title.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "checkpoint_tests")
    return parser.parse_args()


def _checkpoint_config(checkpoint: dict, fallback: Path | None) -> dict:
    config = checkpoint.get("config")
    if isinstance(config, dict):
        return config
    if fallback is None:
        raise ValueError("checkpoint has no config snapshot; supply --config.")
    return load_config(fallback)


def load_agent(checkpoint_path: Path, *, device: str, fallback_config: Path | None):
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    saved = torch.load(checkpoint_path, map_location=device)
    if not isinstance(saved, dict):
        raise ValueError("checkpoint must contain a mapping.")
    config = _checkpoint_config(saved, fallback_config)
    env = RadarEnvironment(config)
    state = env.reset(seed=0, joint=True)
    agent = build_agent(config, state, device)
    agent.policy.actor.load_state_dict(saved["actor"])
    agent.policy.critic.load_state_dict(saved["critic"])
    if agent.policy.safety_critic is not None:
        safety_state = saved.get("safety_critic")
        if safety_state is None:
            raise ValueError("safety-enabled config requires safety_critic checkpoint weights.")
        agent.policy.safety_critic.load_state_dict(safety_state)
    agent.residual_scale = float(saved.get("residual_scale", agent.residual_scale))
    agent.policy.actor.eval(); agent.policy.critic.eval()
    if agent.policy.safety_critic is not None:
        agent.policy.safety_critic.eval()
    return agent, env, config, int(saved.get("episode", -1)) + 1


def rollout(agent, env: RadarEnvironment, *, seed: int, deterministic: bool) -> dict:
    state = env.reset(seed=seed, joint=True)
    reference = state.reference_lla.copy()
    positions = [lla_to_enu(state.detector_positions, reference)]
    target = state.target_position_enu.copy()
    records: list[dict] = []
    while True:
        actions, policy_step = agent.act_with_details(state, deterministic=deterministic)
        next_state, reward, terminated, truncated, info = env.step(actions, joint=True)
        metrics = info["metrics"]
        raw_fraction = (policy_step.actions[:, 5] + 1.0) / 2.0
        safe_fraction = (policy_step.safe_actions[:, 5] + 1.0) / 2.0
        records.append({
            "step": int(state.step_index + 1),
            "reward": float(reward),
            "detection_probability": float(metrics["detection_probability"]),
            "localization_rmse": float(metrics["localization_rmse"]),
            "spoofing_probability": float(metrics["spoofing_probability"]),
            "intervention": bool(policy_step.intervention),
            "correction_m": float(policy_step.correction_m),
            "raw_movement_fraction": raw_fraction.tolist(),
            "safe_movement_fraction": safe_fraction.tolist(),
            "mean_abs_residual": float(np.mean(np.abs(policy_step.residual_logits))),
            "minimum_threat_margin_m": float(np.min(next_state.threat_margins_m)),
            "violated_constraints": list(info["violated_constraints"]),
        })
        positions.append(lla_to_enu(next_state.detector_positions, reference))
        state = next_state
        if terminated or truncated:
            break
    return {
        "seed": seed,
        "reference_lla": reference.tolist(),
        "target_enu": target.tolist(),
        "threat_radius_m": float(state.threat_radius_m),
        "positions_enu": np.asarray(positions).tolist(),
        "steps": records,
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }


def plot(data: dict, *, title: str, output: Path) -> None:
    positions = np.asarray(data["positions_enu"], dtype=float)
    target = np.asarray(data["target_enu"], dtype=float)
    steps = data["steps"]
    index = np.arange(1, len(steps) + 1)
    rewards = np.asarray([row["reward"] for row in steps])
    pd = np.asarray([row["detection_probability"] for row in steps])
    rmse = np.asarray([row["localization_rmse"] for row in steps])
    spoof = np.asarray([row["spoofing_probability"] for row in steps])
    residual = np.asarray([row["mean_abs_residual"] for row in steps])
    raw_fraction = np.asarray([np.mean(row["raw_movement_fraction"]) for row in steps])
    safe_fraction = np.asarray([np.mean(row["safe_movement_fraction"]) for row in steps])
    margins = np.asarray([row["minimum_threat_margin_m"] for row in steps])
    intervention_steps = [row["step"] for row in steps if row["intervention"]]

    figure, axes = plt.subplots(2, 2, figsize=(13, 9))
    spatial = axes[0, 0]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for detector in range(positions.shape[1]):
        color = colors[detector % len(colors)]
        spatial.plot(positions[:, detector, 0] / 1000, positions[:, detector, 1] / 1000, color=color, linewidth=1.8, label=f"Radar {detector + 1}")
        spatial.scatter(* (positions[0, detector, :2] / 1000), color=color, s=42, marker="o", zorder=3)
        spatial.scatter(* (positions[-1, detector, :2] / 1000), color=color, s=55, marker="X", zorder=3)
    spatial.scatter(target[0] / 1000, target[1] / 1000, color="crimson", s=150, marker="*", label="Target", zorder=4)
    spatial.add_patch(Circle((target[0] / 1000, target[1] / 1000), data["threat_radius_m"] / 1000, fill=False, color="crimson", linestyle="--", linewidth=1.6, label="Threat boundary"))
    for step in intervention_steps:
        spatial.scatter(positions[step, :, 0] / 1000, positions[step, :, 1] / 1000, marker="x", color="black", s=32, zorder=5)
    spatial.set(title="ENU trajectories", xlabel="East (km)", ylabel="North (km)")
    spatial.set_aspect("equal", adjustable="box"); spatial.grid(alpha=0.25); spatial.legend(frameon=False, fontsize=8, loc="best")

    reward_axis = axes[0, 1]
    reward_axis.plot(index, rewards, color="#2878B5", label="Step reward")
    cumulative_axis = reward_axis.twinx()
    cumulative_axis.plot(index, np.cumsum(rewards), color="#E69F00", label="Cumulative reward")
    reward_axis.set(title="Reward", xlabel="Step", ylabel="Step reward")
    cumulative_axis.set_ylabel("Cumulative reward")
    reward_axis.grid(alpha=0.25)
    lines, labels = reward_axis.get_legend_handles_labels(); right_lines, right_labels = cumulative_axis.get_legend_handles_labels()
    reward_axis.legend(lines + right_lines, labels + right_labels, frameon=False, loc="best")

    task_axis = axes[1, 0]
    task_axis.plot(index, pd, label="$P_D$", color="#2878B5")
    task_axis.plot(index, spoof, label="$P_{spoof}$", color="#E69F00")
    rmse_axis = task_axis.twinx(); rmse_axis.plot(index, rmse, label="RMSE", color="#009E73")
    task_axis.set(title="Task metrics", xlabel="Step", ylabel="Probability"); rmse_axis.set_ylabel("RMSE (m)"); task_axis.grid(alpha=0.25)
    lines, labels = task_axis.get_legend_handles_labels(); right_lines, right_labels = rmse_axis.get_legend_handles_labels(); task_axis.legend(lines + right_lines, labels + right_labels, frameon=False, loc="best")

    action_axis = axes[1, 1]
    action_axis.plot(index, residual, label="Mean |directional residual|", color="#CC79A7")
    action_axis.plot(index, raw_fraction, label="Raw movement fraction", color="#56B4E9")
    action_axis.plot(index, safe_fraction, label="Executed movement fraction", color="#0072B2", linestyle="--")
    margin_axis = action_axis.twinx(); margin_axis.plot(index, margins / 1000, label="Minimum threat margin", color="#D55E00", alpha=0.75)
    action_axis.set(title="Policy action and safety margin", xlabel="Step", ylabel="Bounded action")
    margin_axis.set_ylabel("Minimum threat margin (km)"); action_axis.grid(alpha=0.25)
    lines, labels = action_axis.get_legend_handles_labels(); right_lines, right_labels = margin_axis.get_legend_handles_labels(); action_axis.legend(lines + right_lines, labels + right_labels, frameon=False, fontsize=8, loc="best")

    figure.suptitle(title, y=0.995); figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight"); plt.close(figure)


def available_output_path(path: Path) -> Path:
    """Avoid overwriting a PNG that may be open and locked on Windows."""
    if not path.exists():
        return path
    for index in range(1, 1000):
        candidate = path.with_stem(f"{path.stem}-{index:02d}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"could not find an available output name for {path}")


def main() -> None:
    args = parse_args()
    if args.max_steps is not None and args.max_steps <= 0:
        raise ValueError("--max-steps must be a positive integer.")
    agent, env, config, checkpoint_episode = load_agent(args.checkpoint, device=args.device, fallback_config=args.config)
    original_max_steps = int(config.get("task", {}).get("max_steps", 100))
    if args.max_steps is not None:
        # RadarEnvironment reads task.max_steps at each step.  Alter only this
        # in-memory test copy, preserving the model file and training YAML.
        if not isinstance(env.config.get("task"), dict):
            raise ValueError("checkpoint config has no task mapping for --max-steps override.")
        env.config["task"]["max_steps"] = int(args.max_steps)
    data = rollout(agent, env, seed=args.seed, deterministic=not args.stochastic)
    checkpoint_name = args.checkpoint.parent.name
    label = args.label or checkpoint_name
    safe_label = "".join(character if character.isalnum() or character in "-_" else "_" for character in label)
    active_max_steps = int(env.config["task"]["max_steps"])
    stem = f"{safe_label}_{args.checkpoint.stem}_seed{args.seed}_h{active_max_steps}"
    image_path = available_output_path(args.output_dir / f"{stem}.png")
    json_path = image_path.with_suffix(".json")
    title = f"{label}: {args.checkpoint.stem} (checkpoint ep {checkpoint_episode}, Test-ID seed {args.seed}, horizon {active_max_steps})"
    plot(data, title=title, output=image_path)
    data["checkpoint"] = str(args.checkpoint); data["checkpoint_episode"] = checkpoint_episode; data["deterministic"] = not args.stochastic
    data["test_max_steps"] = active_max_steps; data["training_max_steps"] = original_max_steps; data["label"] = label
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"image": str(image_path), "trajectory": str(json_path), "steps": len(data["steps"]), "terminated": data["terminated"], "test_max_steps": active_max_steps}, ensure_ascii=False))


if __name__ == "__main__":
    main()
