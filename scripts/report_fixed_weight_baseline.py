"""Generate a reproducible report and figures for fixed-weight JointPPO runs.

The script reads run directories produced by ``train_jointppo.py``.  It does
not modify training artefacts: all report files are written to ``reports/`` by
default, so the raw, ignored ``runs/`` directory remains local to each host.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a fixed-weight baseline report from JointPPO run directories.")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--run-prefix", default="20260929-", help="Only analyse run directories whose name starts with this value.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "fixed_weight_baseline_20260929")
    return parser.parse_args()


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _mean(value) -> float:
    return float(value["mean"] if isinstance(value, dict) else value)


def _std(value) -> float:
    return float(value.get("std", 0.0) if isinstance(value, dict) else 0.0)


def _cross_seed(values: list[float]) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) if len(values) > 1 else 0.0)


def _format(mean: float, std: float, digits: int = 2) -> str:
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def find_runs(runs_root: Path, prefix: str) -> list[Path]:
    candidates = []
    for validation_path in runs_root.rglob("validation.json"):
        run_dir = validation_path.parent
        if run_dir.name.startswith(prefix) and (run_dir / "metrics.json").is_file() and (run_dir / "run_metadata.json").is_file():
            candidates.append(run_dir)
    if not candidates:
        raise FileNotFoundError(f"No completed run directories matching {prefix!r} below {runs_root}.")
    return sorted(candidates)


def collect_run(run_dir: Path) -> dict:
    metadata = _load_json(run_dir / "run_metadata.json")
    validation = _load_json(run_dir / "validation.json")
    metrics = _load_json(run_dir / "metrics.json")
    if not validation:
        raise ValueError(f"{run_dir} has an empty validation.json.")
    best_rows = [row for row in validation if row.get("is_best")]
    best = best_rows[-1] if best_rows else max(validation, key=lambda row: row["selection_value"])
    return {
        "run_dir": run_dir,
        "run": run_dir.name,
        "seed": int(metadata["seed"]),
        "metrics": metrics,
        "validation": validation,
        "best": best,
        "final": validation[-1],
        "completed_episodes": len(metrics),
    }


def split_metrics(row: dict, split: str) -> dict[str, float]:
    aggregate = row[split]["aggregate"]
    return {
        "episode_return": _mean(aggregate["mean_reward"]),
        "episode_return_scene_std": _std(aggregate["mean_reward"]),
        "mean_steps": _mean(aggregate["mean_steps"]),
        "pd": _mean(aggregate["mean_detection_probability"]),
        "rmse": _mean(aggregate["mean_localization_rmse"]),
        "spoof": _mean(aggregate["mean_spoofing_probability"]),
        "termination_rate": _mean(aggregate["termination_rate"]),
        "threat_rate": _mean(aggregate["constraint_violation_rate"].get("outside_threat_zone", 0.0)),
    }


def write_csv(runs: list[dict], output_dir: Path) -> None:
    fields = ["run", "seed", "best_episode", "completed_episodes", "split", "episode_return", "episode_return_scene_std", "mean_steps", "pd", "rmse", "spoof", "termination_rate", "threat_rate", "final_episode_return"]
    with (output_dir / "best_checkpoint_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            for split in ("id", "ood"):
                writer.writerow({
                    "run": run["run"], "seed": run["seed"], "best_episode": run["best"]["episode"] + 1,
                    "completed_episodes": run["completed_episodes"], "split": split,
                    **split_metrics(run["best"], split),
                    "final_episode_return": split_metrics(run["final"], split)["episode_return"],
                })

    fields = ["run", "seed", "episode", "split", "episode_return", "episode_return_scene_std", "mean_steps", "pd", "rmse", "spoof", "termination_rate", "threat_rate", "is_best"]
    with (output_dir / "validation_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            for row in run["validation"]:
                for split in ("id", "ood"):
                    writer.writerow({"run": run["run"], "seed": run["seed"], "episode": row["episode"] + 1, "split": split, "is_best": bool(row.get("is_best")), **split_metrics(row, split)})


def plot_training_curves(runs: list[dict], figures_dir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    metrics = [("reward", "Training episode return"), ("mean_detection_probability", "Mean $P_D$"), ("mean_localization_rmse", "Mean RMSE (m)"), ("mean_spoofing_probability", "Mean $P_{spoof}$")]
    for axis, (field, label) in zip(axes.flat, metrics):
        for run in runs:
            values = np.asarray([row[field] for row in run["metrics"]], dtype=float)
            window = min(50, len(values))
            smoothed = np.convolve(values, np.ones(window) / window, mode="valid")
            episodes = np.arange(window, len(values) + 1)
            axis.plot(episodes, smoothed, label=f"seed {run['seed']}", linewidth=1.6)
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Training episode")
    axes[1, 1].set_xlabel("Training episode")
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=9)
    fig.suptitle("FW-JPPO training curves (50-episode moving average)", y=0.99)
    fig.tight_layout()
    fig.savefig(figures_dir / "training_curves.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_validation_curves(runs: list[dict], figures_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for split, axis, title in (("id", axes[0], "ID validation"), ("ood", axes[1], "OOD validation")):
        for run in runs:
            episodes = [row["episode"] + 1 for row in run["validation"]]
            returns = [split_metrics(row, split)["episode_return"] for row in run["validation"]]
            axis.plot(episodes, returns, marker="o", markersize=2.8, linewidth=1.2, label=f"seed {run['seed']}")
            best = run["best"]
            axis.scatter(best["episode"] + 1, split_metrics(best, split)["episode_return"], s=46, marker="*", zorder=3)
        axis.set_title(title)
        axis.set_xlabel("Checkpoint episode")
        axis.set_ylabel("Deterministic episode return")
        axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Checkpoint selection: star denotes selected best.pt", y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "validation_returns.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_best_comparison(runs: list[dict], figures_dir: Path) -> None:
    fields = [("episode_return", "Episode return"), ("pd", "$P_D$"), ("rmse", "RMSE (m)"), ("spoof", "$P_{spoof}$")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for axis, (field, label) in zip(axes, fields):
        id_values = [split_metrics(run["best"], "id")[field] for run in runs]
        ood_values = [split_metrics(run["best"], "ood")[field] for run in runs]
        means = [_cross_seed(id_values)[0], _cross_seed(ood_values)[0]]
        errors = [_cross_seed(id_values)[1], _cross_seed(ood_values)[1]]
        axis.bar([0, 1], means, yerr=errors, capsize=4, color=["#2878B5", "#E69F00"], alpha=0.88)
        axis.set_xticks([0, 1], ["ID", "OOD"])
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("FW-JPPO selected checkpoints: mean ± sample SD across training seeds", y=1.03)
    fig.tight_layout()
    fig.savefig(figures_dir / "best_id_ood_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_report(runs: list[dict], output_dir: Path) -> None:
    summaries = {split: {field: _cross_seed([split_metrics(run["best"], split)[field] for run in runs]) for field in ("episode_return", "pd", "rmse", "spoof", "termination_rate", "threat_rate")} for split in ("id", "ood")}
    id_return_ratio = summaries["ood"]["episode_return"][0] / summaries["id"]["episode_return"][0]
    per_seed = "\n".join(
        f"| {run['seed']} | {run['best']['episode'] + 1} | {run['completed_episodes']} | {split_metrics(run['best'], 'id')['episode_return']:.2f} | {split_metrics(run['best'], 'ood')['episode_return']:.2f} | {split_metrics(run['final'], 'id')['episode_return']:.2f} |"
        for run in runs
    )
    report = f"""# FW-JPPO Fixed-Weight Baseline Report

## Scope

This report analyses {len(runs)} fixed-weight, physics-guided JointPPO training runs generated on 2026-09-29. The reward is

$$r=0.4P_D+0.3/(1+\\mathrm{{RMSE}}/100)+0.3(1-P_{{spoof}})-10N_{{violation}}-25I_{{terminal}}.$$

Each reported model is the run's `best.pt`, selected from its deterministic ID validation checkpoints. Raw local training artefacts remain under `runs/`; this report is reproducible via `python scripts/report_fixed_weight_baseline.py`.

## Selected-checkpoint results

| Metric | ID validation | OOD validation |
|---|---:|---:|
| Episode return | {_format(*summaries['id']['episode_return'])} | {_format(*summaries['ood']['episode_return'])} |
| Mean $P_D$ | {_format(*summaries['id']['pd'], 3)} | {_format(*summaries['ood']['pd'], 3)} |
| Mean RMSE (m) | {_format(*summaries['id']['rmse'])} | {_format(*summaries['ood']['rmse'])} |
| Mean $P_{{spoof}}$ | {_format(*summaries['id']['spoof'], 3)} | {_format(*summaries['ood']['spoof'], 3)} |
| Termination rate | {_format(*summaries['id']['termination_rate'], 3)} | {_format(*summaries['ood']['termination_rate'], 3)} |
| `outside_threat_zone` rate | {_format(*summaries['id']['threat_rate'], 3)} | {_format(*summaries['ood']['threat_rate'], 3)} |

Values are mean ± sample standard deviation across training seeds, not uncertainty across scenes.

| Training seed | Selected episode | Completed episodes | ID selected return | OOD selected return | ID final return |
|---:|---:|---:|---:|---:|---:|
{per_seed}

## Findings

1. **A strong, stable ID baseline.** The selected policies achieve high detection, low localisation error, lower spoofing success, and zero observed safety violations on the current fixed ID validation set.
2. **Poor range-shift generalisation.** OOD return retains only {id_return_ratio:.1%} of ID return. The principal losses are detection and anti-spoofing, not constraint satisfaction.
3. **Early stopping is necessary.** At least one seed's final checkpoint substantially underperforms its selected checkpoint; subsequent experiments must compare `best.pt`, never `latest.pt`.
4. **This is validation evidence, not a paper Test result.** The present ID and OOD lists contain five scenes each, and both were observed during checkpoint selection. Freeze separate, unseen Test-ID/Test-OOD seed sets before publishing a main table.

## Figures

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD selected-checkpoint comparison](figures/best_id_ood_comparison.png)

## Next experimental step

Use this version as the frozen `FW-JPPO` baseline. Add Rule-Equal and Rule-Tuned, then evaluate FW-JPPO/AW-JPPO/BO-JPPO with identical training budgets and independent Test-ID/Test-OOD sets. Select checkpoints using a reward-independent, safety-first multi-objective validation criterion before final testing.
"""
    (output_dir / "baseline_report.md").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    runs = [collect_run(path) for path in find_runs(args.runs_root, args.run_prefix)]
    output_dir = args.output_dir
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    write_csv(runs, output_dir)
    plot_training_curves(runs, figures_dir)
    plot_validation_curves(runs, figures_dir)
    plot_best_comparison(runs, figures_dir)
    write_report(runs, output_dir)
    print(f"report={output_dir / 'baseline_report.md'}")


if __name__ == "__main__":
    main()
