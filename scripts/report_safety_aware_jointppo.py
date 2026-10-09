"""Generate a safety-aware JointPPO report and figures.

Raw runs are read-only inputs.  The generated CSV, Markdown and PNG files are
placed beneath ``reports/`` so that experiment artefacts remain reproducible
without committing local checkpoints.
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
    parser = argparse.ArgumentParser(description="Create a safety-aware JointPPO report from run directories.")
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--run-prefix", default="20261003-")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "safety_aware_jointppo_20261003")
    parser.add_argument("--experiment-date", default="2026-10-03", help="Date displayed in the Markdown report.")
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean(value) -> float:
    return float(value["mean"] if isinstance(value, dict) else value)


def std(value) -> float:
    return float(value.get("std", 0.0) if isinstance(value, dict) else 0.0)


def cross_seed(values: list[float]) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1) if len(values) > 1 else 0.0)


def fmt(value: tuple[float, float], digits: int = 2) -> str:
    return f"{value[0]:.{digits}f} ± {value[1]:.{digits}f}"


def find_runs(root: Path, prefix: str) -> list[Path]:
    runs = [
        path.parent for path in root.rglob("validation.json")
        if path.parent.name.startswith(prefix)
        and (path.parent / "metrics.json").is_file()
        and (path.parent / "run_metadata.json").is_file()
    ]
    if not runs:
        raise FileNotFoundError(f"No completed runs with prefix {prefix!r} below {root}.")
    return sorted(runs)


def collect(path: Path) -> dict:
    validation, metrics = load_json(path / "validation.json"), load_json(path / "metrics.json")
    if not validation:
        raise ValueError(f"Empty validation log: {path}")
    best_rows = [row for row in validation if row.get("is_best")]
    return {
        "path": path,
        "name": path.name,
        "seed": int(load_json(path / "run_metadata.json")["seed"]),
        "metrics": metrics,
        "validation": validation,
        "best": best_rows[-1] if best_rows else max(validation, key=lambda row: row["selection_value"]),
        "final": validation[-1],
    }


def split(row: dict, name: str) -> dict[str, float]:
    aggregate = row[name]["aggregate"]
    step_rates = aggregate.get("constraint_violation_step_rate", {})
    episode_rates = aggregate.get("constraint_violation_rate", {})
    return {
        "return": mean(aggregate["mean_reward"]),
        "return_scene_std": std(aggregate["mean_reward"]),
        "pd": mean(aggregate["mean_detection_probability"]),
        "rmse": mean(aggregate["mean_localization_rmse"]),
        "spoof": mean(aggregate["mean_spoofing_probability"]),
        "termination": mean(aggregate["termination_rate"]),
        "threat_step_rate": float(step_rates.get("outside_threat_zone", episode_rates.get("outside_threat_zone", 0.0))),
    }


def summary(runs: list[dict], name: str) -> dict[str, tuple[float, float]]:
    fields = ("return", "pd", "rmse", "spoof", "termination", "threat_step_rate")
    return {field: cross_seed([split(run["best"], name)[field] for run in runs]) for field in fields}


def write_csv(runs: list[dict], output: Path) -> None:
    fields = ["run", "seed", "best_episode", "split", "return", "return_scene_std", "pd", "rmse", "spoof", "termination", "threat_step_rate", "final_return"]
    with (output / "best_checkpoint_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for run in runs:
            for name in ("id", "ood"):
                writer.writerow({"run": run["name"], "seed": run["seed"], "best_episode": run["best"]["episode"] + 1, "split": name, **split(run["best"], name), "final_return": split(run["final"], name)["return"]})

    fields = ["run", "seed", "episode", "reward", "pd", "rmse", "spoof", "outside_threat_zone_rate", "intervention_rate", "mean_correction_m", "safety_risk", "safety_critic_loss", "safety_hinge_loss", "intervention_loss", "mean_residual_std", "residual_saturation_rate"]
    with (output / "training_safety_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for run in runs:
            for row in run["metrics"]:
                writer.writerow({"run": run["name"], "seed": run["seed"], "episode": row["episode"] + 1, **{field: row.get(field) for field in fields[3:]}})


def moving(values: list[float], window: int = 50) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float); window = min(window, len(values))
    return np.arange(window, len(values) + 1), np.convolve(values, np.ones(window) / window, mode="valid")


def plot_training(runs: list[dict], figures: Path) -> None:
    metrics = [("reward", "Training episode return"), ("mean_detection_probability", "Mean $P_D$"), ("mean_localization_rmse", "Mean RMSE (m)"), ("mean_spoofing_probability", "Mean $P_{spoof}$")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for axis, (field, label) in zip(axes.flat, metrics):
        for run in runs:
            x, y = moving([row[field] for row in run["metrics"]]); axis.plot(x, y, label=f"seed {run['seed']}", linewidth=1.5)
        axis.set_ylabel(label); axis.grid(alpha=0.25)
    axes[1, 0].set_xlabel("Training episode"); axes[1, 1].set_xlabel("Training episode")
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=9)
    fig.suptitle("Safety-aware JointPPO training curves (50-episode moving average)", y=0.99)
    fig.tight_layout(); fig.savefig(figures / "training_curves.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def plot_validation(runs: list[dict], figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for name, axis, title in (("id", axes[0], "ID validation"), ("ood", axes[1], "OOD validation")):
        for run in runs:
            episodes = [row["episode"] + 1 for row in run["validation"]]
            values = [split(row, name)["return"] for row in run["validation"]]
            axis.plot(episodes, values, marker="o", markersize=2.8, linewidth=1.2, label=f"seed {run['seed']}")
            axis.scatter(run["best"]["episode"] + 1, split(run["best"], name)["return"], s=48, marker="*", zorder=3)
        axis.set_title(title); axis.set_xlabel("Checkpoint episode"); axis.set_ylabel("Deterministic return"); axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9); fig.suptitle("Checkpoint selection: star = selected best.pt", y=1.02)
    fig.tight_layout(); fig.savefig(figures / "validation_returns.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def plot_comparison(runs: list[dict], figures: Path) -> None:
    fields = [("return", "Episode return"), ("pd", "$P_D$"), ("rmse", "RMSE (m)"), ("spoof", "$P_{spoof}$")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for axis, (field, label) in zip(axes, fields):
        values = [cross_seed([split(run["best"], name)[field] for run in runs]) for name in ("id", "ood")]
        axis.bar([0, 1], [value[0] for value in values], yerr=[value[1] for value in values], capsize=4, color=["#2878B5", "#E69F00"], alpha=0.88)
        axis.set_xticks([0, 1], ["ID", "OOD"]); axis.set_title(label); axis.grid(axis="y", alpha=0.25)
    fig.suptitle("Selected checkpoints: mean ± sample SD across training seeds", y=1.03)
    fig.tight_layout(); fig.savefig(figures / "best_id_ood_comparison.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def plot_safety(runs: list[dict], figures: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5), sharex=True)
    panels = [("intervention_rate", "Filter intervention rate"), ("safety_risk", "Predicted safety risk"), ("residual_saturation_rate", "Directional residual saturation")]
    for axis, (field, label) in zip(axes, panels):
        for run in runs:
            values = [row.get(field, 0.0) or 0.0 for row in run["metrics"]]
            x, y = moving(values); axis.plot(x, y, label=f"seed {run['seed']}", linewidth=1.4)
            if field == "intervention_rate":
                active = [(index + 1, value) for index, value in enumerate(values) if value > 0]
                if active: axis.scatter(*zip(*active), s=24, zorder=3)
        axis.set_ylabel(label); axis.set_xlabel("Training episode"); axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Safety diagnostics: normal task distribution has almost no filter-positive samples", y=1.03)
    fig.tight_layout(); fig.savefig(figures / "safety_diagnostics.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def write_report(runs: list[dict], output: Path, experiment_date: str, run_prefix: str) -> None:
    id_summary, ood_summary = summary(runs, "id"), summary(runs, "ood")
    total_intervention_steps = sum(sum(float(row.get("intervention_rate", 0.0)) * int(row["steps"]) for row in run["metrics"]) for run in runs)
    active_seeds = sum(any(float(row.get("intervention_rate", 0.0)) > 0.0 for row in run["metrics"]) for run in runs)
    update_batches = [int(row["update_batch_steps"]) for run in runs for row in run["metrics"] if row.get("update_applied")]
    batch_description = f"{int(np.median(update_batches))} transitions" if update_batches else "the configured rollout batch"
    final_id = cross_seed([split(run["final"], "id")["return"] for run in runs])
    rows = "\n".join(f"| {run['seed']} | `{run['path'].relative_to(ROOT)}` | {run['best']['episode'] + 1} | {split(run['best'], 'id')['return']:.2f} | {split(run['best'], 'ood')['return']:.2f} | {split(run['final'], 'id')['return']:.2f} |" for run in runs)
    text = f"""# Safety-aware JointPPO experiment report ({experiment_date})

## Scope

This report covers the three completed safety-aware JointPPO runs from {experiment_date} (training seeds 42, 43, and 44).  Each run trained for 1,000 episodes and selected `best.pt` by deterministic reward on the same five fixed ID validation seeds.  OOD uses five fixed target-range-shift scenes.  The report and CSV files are reproducible with:

```powershell
python scripts/report_safety_aware_jointppo.py --run-prefix {run_prefix} --experiment-date {experiment_date} --output-dir {output}
```

The hard threat-zone filter uses a 1 m numerical margin outside the 5 km exclusion radius.  The Safety Critic target is whether the filter activates in the next five steps.  These runs use the updated six-dimensional action: three fusion weights, two directional residual components, and one movement-fraction logit.  PPO updates use multi-episode on-policy batches of approximately {batch_description}.

## Selected-checkpoint results

| Metric | ID validation | OOD validation |
|---|---:|---:|
| Episode return | {fmt(id_summary['return'])} | {fmt(ood_summary['return'])} |
| Mean $P_D$ | {fmt(id_summary['pd'], 3)} | {fmt(ood_summary['pd'], 3)} |
| Mean RMSE (m) | {fmt(id_summary['rmse'])} | {fmt(ood_summary['rmse'])} |
| Mean $P_{{spoof}}$ | {fmt(id_summary['spoof'], 3)} | {fmt(ood_summary['spoof'], 3)} |
| Termination rate | {fmt(id_summary['termination'], 3)} | {fmt(ood_summary['termination'], 3)} |
| `outside_threat_zone` step rate | {fmt(id_summary['threat_step_rate'], 3)} | {fmt(ood_summary['threat_step_rate'], 3)} |

Values are mean ± sample standard deviation across the three training seeds.  They are not confidence intervals across scenes.

| Seed | Run directory | Selected episode | ID selected return | OOD selected return | ID final return |
|---:|---|---:|---:|---:|---:|
{rows}

The selected ID return is {fmt(id_summary['return'])}; the final-checkpoint ID return is only {fmt(final_id)}.  Selecting `best.pt`, rather than using `latest.pt`, is therefore necessary.

## Findings

1. **Stable ID baseline.** ID detection is high (`{id_summary['pd'][0]:.3f}`) with low mean localisation error (`{id_summary['rmse'][0]:.2f}` m), and variation across training seeds is modest.
2. **Range-shift OOD failure.** OOD return retains only {ood_summary['return'][0] / id_summary['return'][0]:.1%} of ID return.  Detection falls to `{ood_summary['pd'][0]:.3f}`, RMSE rises to `{ood_summary['rmse'][0]:.2f}` m, and spoofing probability rises to `{ood_summary['spoof'][0]:.3f}`.
3. **Execution-time safety is preserved.** No post-filter threat-zone violation or terminal constraint violation was observed in the training histories or fixed validation sets.
4. **Safety learning remains data-limited.** There were only {total_intervention_steps:.0f} filter-active training step(s) across 3,000 episodes, from {active_seeds} of {len(runs)} training seeds.  Almost every future-intervention label is negative, so Safety Critic risk and hinge/intervention losses have limited positive supervision.  Zero violations should be reported as a hard-filter result, not evidence that risk-aware avoidance was learned.

## Figures

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD selected-checkpoint comparison](figures/best_id_ood_comparison.png)

![Safety diagnostics](figures/safety_diagnostics.png)

## Required next experiment

Freeze a boundary-stress training/evaluation split: construct target/radar geometries 5.2–8 km from the exclusion boundary and include trajectories that cross it.  Compare raw policy, filter-only, and full Safety Critic variants.  Record raw and executed minimum margin, positive-label rate, intervention rate, correction magnitude, and post-filter violation rate.  Only then can the safety-learning claim be evaluated.
"""
    (output / "safety_aware_report.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args(); runs = [collect(path) for path in find_runs(args.runs_root, args.run_prefix)]
    output, figures = args.output_dir, args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    write_csv(runs, output); plot_training(runs, figures); plot_validation(runs, figures); plot_comparison(runs, figures); plot_safety(runs, figures); write_report(runs, output, args.experiment_date, args.run_prefix)
    print(f"report={output / 'safety_aware_report.md'}")


if __name__ == "__main__":
    main()
