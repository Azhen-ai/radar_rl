"""Track deterministic actor fusion weights over FW autoregressive checkpoints.

Example, from the repository root::

    python scripts/analyze_fw_fusion_weight_evolution.py --device cpu

The script evaluates every checkpoint on the same fixed state bank, then writes
CSV, JSON and PNG results under ``reports/fw_fusion_weight_evolution``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from analyze_policy_conditioning import load_agent


DEFAULT_RUNS = ("20261024-144924", "20261024-153526", "20261024-162121")
TASKS = ("detection", "localization", "spoofing")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs" / "fw_fusion_autoregressive" / "fw_fusion_autoregressive")
    parser.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS), help="Run directory names below --runs-root.")
    parser.add_argument("--evaluation-summary", type=Path, default=ROOT / "reports" / "测试" / "fw_fusion_autoregressive_test" / "fw_fusion_autoregressive_test" / "summary.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "fw_fusion_weight_evolution")
    parser.add_argument("--reference-run", default="20261024-153526")
    parser.add_argument("--seeds", type=int, nargs="+", default=[31001, 31002, 31003, 31004, 31005])
    parser.add_argument("--state-stride", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def checkpoint_episode(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[1])


def evaluation_rewards(path: Path) -> dict[tuple[str, int], float]:
    result = {}
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            run = Path(row["run"].replace("\\", "/")).name
            result[(run, int(row["episode"]))] = float(row["mean_reward"])
    return result


@torch.no_grad()
def fixed_state_bank(agent, environment, seeds: list[int], stride: int):
    observations, directions = [], []
    task_weights, contexts = [], []
    for seed in seeds:
        state = environment.reset(seed=seed, joint=True)
        step = 0
        while True:
            if step % stride == 0:
                observations.append(state.policy_observations.copy())
                directions.append(state.physical_directions.reshape(len(state.detector_positions), -1).copy())
                contexts.append(state.global_state.copy())
                if state.task_weights is not None:
                    task_weights.append(state.task_weights.copy())
            actions = agent.act(state, deterministic=True)
            state, _, terminated, truncated, _ = environment.step(actions, joint=True)
            step += 1
            if terminated or truncated:
                break
    return np.stack(observations), np.stack(directions), np.stack(contexts), (None if not task_weights else np.stack(task_weights))


@torch.no_grad()
def infer(actor, observations, directions, contexts, task_weights, device):
    obs = torch.as_tensor(observations, dtype=torch.float32, device=device)
    dirs = torch.as_tensor(directions, dtype=torch.float32, device=device)
    kwargs = {}
    if actor.global_context_dim:
        kwargs["global_context"] = torch.as_tensor(contexts, dtype=torch.float32, device=device)
    if actor.task_cross_attention:
        kwargs["task_weights"] = torch.as_tensor(task_weights, dtype=torch.float32, device=device)
    actions = actor.mean_actions(obs, dirs, **kwargs)
    dist, _ = actor(obs, dirs, actions, **kwargs)
    return actions[..., :3].cpu().numpy(), dist.concentration.cpu().numpy()


def main() -> None:
    args = parse_args()
    if args.state_stride < 1:
        raise ValueError("state-stride must be positive")
    reference = args.runs_root / args.reference_run / "best.pt"
    agent, environment, _ = load_agent(reference, args.device)
    observations, directions, contexts, task_weights = fixed_state_bank(agent, environment, args.seeds, args.state_stride)
    rewards = evaluation_rewards(args.evaluation_summary)
    rows = []
    for run in args.runs:
        metadata = json.loads((args.runs_root / run / "run_metadata.json").read_text(encoding="utf-8"))
        seed = int(metadata["seed"])
        checkpoints = sorted((args.runs_root / run / "checkpoints").glob("episode_*.pt"), key=checkpoint_episode)
        for checkpoint in checkpoints:
            episode = checkpoint_episode(checkpoint)
            saved = torch.load(checkpoint, map_location=args.device, weights_only=False)
            agent.policy.actor.load_state_dict(saved["actor"])
            weights, concentration = infer(agent.policy.actor, observations, directions, contexts, task_weights, args.device)
            for radar in range(weights.shape[1]):
                for task, task_name in enumerate(TASKS):
                    values = weights[:, radar, task]
                    rows.append({
                        "run": run, "seed": seed, "episode": episode,
                        "test_reward": rewards.get((run, episode), np.nan),
                        "radar": radar + 1, "task": task_name,
                        "mean_weight": float(values.mean()), "std_weight": float(values.std()),
                        "mean_concentration": float(concentration[:, radar, task].mean()),
                    })
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "weight_evolution.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    colors = dict(zip(TASKS, ("#2474B5", "#E58B25", "#3A9D5D")))
    fig, axes = plt.subplots(len(args.runs), 1, figsize=(10, 3.5 * len(args.runs) + 1), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for axis, run in zip(axes, args.runs):
        run_rows = [row for row in rows if row["run"] == run]
        episodes = sorted({row["episode"] for row in run_rows})
        for task in TASKS:
            means = [np.mean([row["mean_weight"] for row in run_rows if row["episode"] == ep and row["task"] == task]) for ep in episodes]
            axis.plot(episodes, means, marker="o", ms=3, color=colors[task], label=task)
        reward_axis = axis.twinx()
        reward_axis.plot(episodes, [rewards.get((run, ep), np.nan) for ep in episodes], color="#555555", ls="--", lw=1.4, label="test reward")
        axis.set_ylabel("mean weight")
        reward_axis.set_ylabel("test reward")
        seed = next(row["seed"] for row in run_rows)
        axis.set_title(f"{run} (seed {seed})")
        axis.set_ylim(0, 1)
        axis.grid(alpha=.2)
    axes[0].legend(ncol=3, loc="upper left")
    axes[-1].set_xlabel("training episode")
    fig.tight_layout(); fig.savefig(args.output / "weights_and_reward.png", dpi=180); plt.close(fig)

    focus = [row for row in rows if row["run"] == args.reference_run]
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for radar, axis in enumerate(axes, start=1):
        radar_rows = [row for row in focus if row["radar"] == radar]
        episodes = sorted({row["episode"] for row in radar_rows})
        for task in TASKS:
            values = [next(row["mean_weight"] for row in radar_rows if row["episode"] == ep and row["task"] == task) for ep in episodes]
            axis.plot(episodes, values, marker="o", ms=3, color=colors[task], label=task)
        axis.set_ylabel(f"radar {radar}")
        axis.set_ylim(0, 1); axis.grid(alpha=.2)
    axes[0].legend(ncol=3, loc="upper left")
    axes[-1].set_xlabel("training episode")
    fig.suptitle(f"Agent-specific fusion weights: {args.reference_run}")
    fig.tight_layout(); fig.savefig(args.output / "153526_weights_by_radar.png", dpi=180); plt.close(fig)

    aggregate = []
    for run in args.runs:
        run_rows = [row for row in rows if row["run"] == run]
        for episode in sorted({row["episode"] for row in run_rows}):
            item = {"run": run, "episode": episode, "reward": rewards.get((run, episode), np.nan)}
            for task in TASKS:
                item[task] = float(np.mean([row["mean_weight"] for row in run_rows if row["episode"] == episode and row["task"] == task]))
            aggregate.append(item)
    summary = {"fixed_states": len(observations), "state_seeds": args.seeds, "state_stride": args.state_stride, "runs": {}}
    for run in args.runs:
        values = [row for row in aggregate if row["run"] == run]
        reward = np.asarray([row["reward"] for row in values])
        run_summary = {"seed": next(row["seed"] for row in rows if row["run"] == run), "best_test_episode": int(values[int(np.nanargmax(reward))]["episode"])}
        for task in TASKS:
            weight = np.asarray([row[task] for row in values])
            run_summary[task] = {"start": float(weight[0]), "end": float(weight[-1]), "min": float(weight.min()), "max": float(weight.max()), "reward_correlation": float(np.corrcoef(weight, reward)[0, 1]), "delta_reward_correlation": float(np.corrcoef(np.diff(weight), np.diff(reward))[0, 1])}
        summary["runs"][run] = run_summary
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
