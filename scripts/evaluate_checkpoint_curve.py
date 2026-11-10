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
    parser.add_argument("--force-movement-fraction", type=float, default=None, help="Evaluation-only override for the movement fraction in [0, 1].")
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
def evaluate(agent, env: RadarEnvironment, seeds: list[int], *, force_movement_fraction: float | None = None) -> list[dict]:
    rows = []
    for seed in seeds:
        state = env.reset(seed=seed, joint=True)
        total_reward = 0.0
        while True:
            actions, _ = agent.act_with_details(
                state, deterministic=True,
                movement_fraction_override=force_movement_fraction,
            )
            state, reward, terminated, truncated, info = env.step(actions, joint=True)
            total_reward += float(reward)
            if terminated or truncated:
                break
        metrics = info["metrics"]
        rows.append({
            "scene_seed": seed,
            "reward": total_reward,
            "steps": int(state.step_index),
            "terminated": int(terminated),
            "detection_probability": float(metrics["detection_probability"]),
            "localization_rmse": float(metrics["localization_rmse"]),
            "spoofing_probability": float(metrics["spoofing_probability"]),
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


def _group(rows: list[dict], key: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(str(row[key]), []).append(row)
    return grouped


def main() -> None:
    options = parse_args()
    if options.every <= 0:
        raise ValueError("--every must be positive.")
    if len(set(options.seeds)) != len(options.seeds):
        raise ValueError("--seeds must not contain duplicates.")
    if options.force_movement_fraction is not None and not 0.0 <= options.force_movement_fraction <= 1.0:
        raise ValueError("--force-movement-fraction must be in [0, 1].")
    output = options.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "test_manifest.json").write_text(json.dumps({"seeds": options.seeds, "deterministic": True, "force_movement_fraction": options.force_movement_fraction}, indent=2), encoding="utf-8")

    scene_rows, summary_rows = [], []
    for run in run_directories(options):
        checkpoints = sorted((run / "checkpoints").glob("episode_*.pt"))[::options.every]
        if not checkpoints:
            raise ValueError(f"No episode_*.pt checkpoints in {run}")
        for checkpoint in checkpoints:
            agent, env, episode = load_agent(checkpoint, options.device, options.config)
            results = evaluate(agent, env, options.seeds, force_movement_fraction=options.force_movement_fraction)
            for result in results:
                scene_rows.append({"run": str(run.relative_to(ROOT)), "checkpoint": checkpoint.name, "episode": episode, **result})
            rewards = np.asarray([row["reward"] for row in results])
            summary_rows.append({"run": str(run.relative_to(ROOT)), "checkpoint": checkpoint.name, "episode": episode, "mean_reward": float(rewards.mean()), "std_reward": float(rewards.std(ddof=0)), "num_scenes": len(results)})
            print(f"{run.name}  ep {episode:4d}: {rewards.mean():.3f} ± {rewards.std(ddof=0):.3f}")
    write_csv(output / "per_scene.csv", scene_rows)
    write_csv(output / "summary.csv", summary_rows)
    plot(summary_rows, output / "reward_curve.png")


if __name__ == "__main__":
    main()
