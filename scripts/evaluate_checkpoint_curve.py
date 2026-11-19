"""Evaluate a sequence of JointPPO checkpoints on one frozen test set.

This is deliberately separate from training validation: the supplied test
seeds are never used to select ``best.pt``.  Every checkpoint is evaluated
with deterministic policy actions, so changes in the resulting curve reflect
the policy checkpoint rather than newly sampled training scenes/actions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

# Must precede NumPy/Torch imports on some Windows Anaconda installations.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar_rl.environment import RadarEnvironment
from train_jointppo import build_agent, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved checkpoints on an identical fixed test scene set.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path, action="append", help="Run directory, or a timestamp parent containing one run directory. Repeat for multiple runs.")
    source.add_argument("--runs-glob", help="Glob for run directories, e.g. 'runs/20261008-*'.")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(30001, 30021)), help="Frozen Test-ID scene seeds (default: 30001 ... 30020).")
    parser.add_argument("--config", type=Path, default=None, help="Fallback YAML only for legacy checkpoints without an embedded config.")
    parser.add_argument("--device", default="cpu", help="Torch device for inference.")
    parser.add_argument("--every", type=int, default=1, help="Evaluate every Nth saved checkpoint (default: 1).")
    parser.add_argument("--checkpoint-selection", choices=("all", "best", "final", "best-and-final"), default="all", help="best uses validation-selected best.pt; final uses the last episode checkpoint.")
    parser.add_argument("--threads", type=int, default=1, help="Torch CPU threads for small-network inference.")
    parser.add_argument("--force-movement-fraction", type=float, default=None, help="Evaluation-only override for the movement fraction in [0, 1].")
    parser.add_argument("--force-zero-directional-residual", action="store_true", help="Evaluation-only override setting the two directional residual components to zero.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "checkpoint_curve", help="Directory for CSV, manifest, and figure.")
    return parser.parse_args()


def run_directories(options: argparse.Namespace) -> list[Path]:
    candidates = list(options.run or [])
    if options.runs_glob:
        candidates = sorted(ROOT.glob(options.runs_glob))
    resolved: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if (candidate / "checkpoints").is_dir():
            resolved.add(candidate)
        elif candidate.is_dir():
            resolved.update(path.parent for path in candidate.rglob("checkpoints"))
        elif options.run:
            raise FileNotFoundError(candidate)
    if not resolved:
        raise ValueError("No run directories containing checkpoints/ were found.")
    return sorted(resolved)


def checkpoint_config(saved: dict, fallback: Path | None) -> dict:
    config = saved.get("config")
    if isinstance(config, dict):
        return config
    if fallback is None:
        raise ValueError("Checkpoint has no embedded config; pass --config for this legacy checkpoint.")
    return load_config(fallback)


def load_agent(path: Path, device: str, fallback_config: Path | None):
    saved = torch.load(path, map_location=device)
    if not isinstance(saved, dict):
        raise ValueError(f"Checkpoint must contain a mapping: {path}")
    config = checkpoint_config(saved, fallback_config)
    env = RadarEnvironment(config)
    agent = build_agent(config, env.reset(seed=0, joint=True), device)
    agent.policy.actor.load_state_dict(saved["actor"])
    agent.policy.critic.load_state_dict(saved["critic"])
    if agent.policy.safety_critic is not None:
        if saved.get("safety_critic") is None:
            raise ValueError(f"Safety-enabled checkpoint lacks safety critic weights: {path}")
        agent.policy.safety_critic.load_state_dict(saved["safety_critic"])
    agent.residual_scale = float(saved.get("residual_scale", agent.residual_scale))
    agent.policy.actor.eval()
    agent.policy.critic.eval()
    if agent.policy.safety_critic is not None:
        agent.policy.safety_critic.eval()
    return agent, env, int(saved.get("episode", -1)) + 1


@torch.no_grad()
def evaluate(agent, env: RadarEnvironment, seeds: list[int], *, force_movement_fraction: float | None = None, force_zero_directional_residual: bool = False) -> list[dict]:
    rows = []
    for seed in seeds:
        state = env.reset(seed=seed, joint=True)
        total_reward = 0.0
        detections, rmses, spoofing = [], [], []
        while True:
            actions, _ = agent.act_with_details(
                state, deterministic=True,
                movement_fraction_override=force_movement_fraction,
                zero_directional_residual=force_zero_directional_residual,
            )
            state, reward, terminated, truncated, info = env.step(actions, joint=True)
            total_reward += float(reward)
            metrics = info["metrics"]
            detections.append(float(metrics["detection_probability"]))
            rmses.append(float(metrics["localization_rmse"]))
            spoofing.append(float(metrics["spoofing_probability"]))
            if terminated or truncated:
                break
        rows.append({
            "scene_seed": seed,
            "reward": total_reward,
            "steps": int(state.step_index),
            "terminated": int(terminated),
            # Episode means match the main Test-ID protocol and avoid letting
            # a single terminal state stand in for the entire trajectory.
            "mean_detection_probability": float(np.mean(detections)),
            "mean_localization_rmse": float(np.mean(rmses)),
            "mean_spoofing_probability": float(np.mean(spoofing)),
            "final_detection_probability": detections[-1],
            "final_localization_rmse": rmses[-1],
            "final_spoofing_probability": spoofing[-1],
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary: list[dict], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for run, rows in _group(summary, "run").items():
        x = [row["episode"] for row in rows]
        y = np.asarray([row["mean_reward"] for row in rows])
        sd = np.asarray([row["std_reward"] for row in rows])
        axis.plot(x, y, marker="o", markersize=3, label=run)
        axis.fill_between(x, y - sd, y + sd, alpha=0.15)
    axis.set(xlabel="Training episode (checkpoint)", ylabel="Test-set episode return", title="Frozen-scene deterministic checkpoint evaluation")
    axis.grid(alpha=0.3)
    axis.legend(title="run")
    figure.tight_layout()
    figure.savefig(output, dpi=220)
    plt.close(figure)


def plot_task_metrics(summary: list[dict], output: Path) -> None:
    metrics = (
        ("mean_detection_probability", "$P_D$ (higher is better)"),
        ("mean_localization_rmse", "RMSE (m, lower is better)"),
        ("mean_spoofing_probability", "$P_{spoof}$ (lower is better)"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for axis, (name, label) in zip(axes, metrics):
        for run, rows in _group(summary, "run").items():
            rows = sorted(rows, key=lambda row: row["episode"])
            x = [row["episode"] for row in rows]
            y = np.asarray([row[name] for row in rows])
            sd = np.asarray([row[f"std_{name}"] for row in rows])
            axis.plot(x, y, marker="o", markersize=3, label=run)
            axis.fill_between(x, y - sd, y + sd, alpha=0.15)
        axis.set(xlabel="Training episode (checkpoint)", ylabel=label)
        axis.grid(alpha=0.3)
    axes[0].legend(title="run", fontsize=7)
    figure.suptitle("Frozen-scene deterministic checkpoint evaluation: task metrics", y=1.02)
    figure.tight_layout()
    figure.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(figure)


def _group(rows: list[dict], key: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row[key]), []).append(row)
    return grouped


def main() -> None:
    options = parse_args()
    if options.threads < 1:
        raise ValueError("--threads must be positive.")
    torch.set_num_threads(options.threads)
    if options.every <= 0:
        raise ValueError("--every must be positive.")
    if len(set(options.seeds)) != len(options.seeds):
        raise ValueError("--seeds must not contain duplicates.")
    if options.force_movement_fraction is not None and not 0.0 <= options.force_movement_fraction <= 1.0:
        raise ValueError("--force-movement-fraction must be in [0, 1].")
    output = options.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "test_manifest.json").write_text(json.dumps({"seeds": options.seeds, "deterministic": True, "force_movement_fraction": options.force_movement_fraction, "force_zero_directional_residual": options.force_zero_directional_residual, "checkpoint_selection": options.checkpoint_selection}, indent=2), encoding="utf-8")

    scene_rows, summary_rows = [], []
    for run in run_directories(options):
        checkpoints = sorted((run / "checkpoints").glob("episode_*.pt"))[::options.every]
        if not checkpoints:
            raise ValueError(f"No episode_*.pt checkpoints in {run}")
        if options.checkpoint_selection != "all":
            final = sorted((run / "checkpoints").glob("episode_*.pt"))[-1]
            checkpoints = []
            if options.checkpoint_selection in {"best", "best-and-final"}:
                best = run / "best.pt"
                if not best.is_file():
                    raise FileNotFoundError(best)
                checkpoints.append(best)
            if options.checkpoint_selection in {"final", "best-and-final"}:
                checkpoints.append(final)
        for checkpoint in checkpoints:
            agent, env, episode = load_agent(checkpoint, options.device, options.config)
            results = evaluate(
                agent, env, options.seeds,
                force_movement_fraction=options.force_movement_fraction,
                force_zero_directional_residual=options.force_zero_directional_residual,
            )
            for result in results:
                scene_rows.append({"run": str(run.relative_to(ROOT)), "checkpoint": checkpoint.name, "episode": episode, **result})
            rewards = np.asarray([row["reward"] for row in results])
            summary = {"run": str(run.relative_to(ROOT)), "checkpoint": checkpoint.name, "episode": episode, "mean_reward": float(rewards.mean()), "std_reward": float(rewards.std(ddof=0)), "num_scenes": len(results)}
            for metric in ("mean_detection_probability", "mean_localization_rmse", "mean_spoofing_probability"):
                values = np.asarray([row[metric] for row in results])
                summary[metric] = float(values.mean())
                summary[f"std_{metric}"] = float(values.std(ddof=0))
            summary_rows.append(summary)
            write_csv(output / "per_scene.csv", scene_rows)
            write_csv(output / "summary.csv", summary_rows)
            print(f"{run.name} {checkpoint.name} ep {episode:4d}: {rewards.mean():.3f} ± {rewards.std(ddof=0):.3f}", flush=True)
    write_csv(output / "per_scene.csv", scene_rows)
    write_csv(output / "summary.csv", summary_rows)
    plot(summary_rows, output / "reward_curve.png")
    plot_task_metrics(summary_rows, output / "task_metric_curves.png")


if __name__ == "__main__":
    main()
