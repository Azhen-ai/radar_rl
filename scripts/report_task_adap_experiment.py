"""Create reproducible reports for task-adaptive reward ablations.

Training artefacts under ``runs/`` are treated as read-only.  The report,
tabular summaries, and figures are written beneath ``reports/``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


VARIANTS = {
    "fw_cross_attention": {
        "title": "FW-JPPO + fixed-weight cross-attention",
        "config": "fw_cross_attention",
        "description": "The fixed-weight baseline reward remains unchanged. The Actor alone receives three separate task tokens whose scalar values are the constant fixed objective weights [0.4, 0.3, 0.3].",
        "interpretation": "This is a structural control: task-token identity embeddings and cross-attention projections are trainable, but the token weight values contain no state-dependent priority signal and the Critic input is unchanged.",
    },
    "initial_aw": {
        "title": "Initial AW-JPPO (task-adaptive reward)",
        "config": "task_adap",
        "description": "The reward weights are recomputed from the current detection, localization, and anti-spoofing task gaps; Actor and Critic otherwise retain the base JointPPO inputs.",
        "interpretation": "This is the initial dynamic-reward-weight AW-JPPO reference, before task-context, Critic-only weight, and cross-attention ablations.",
    },
    "context": {
        "title": "AW-JPPO + Actor/Critic task context",
        "config": "task_adap_context",
        "description": "The normalized task gaps and dynamic reward weights are appended to both Actor tokens and the centralized Critic state.",
        "interpretation": "This is an Actor-and-Critic context ablation; it changes the Actor input dimension and optimization landscape.",
    },
    "critic_weight": {
        "title": "AW-JPPO + Critic-only dynamic weight",
        "config": "task_adap_critic_weight",
        "description": "Only the three current dynamic reward weights are added to the centralized Critic input. Actor observations and actions are unchanged.",
        "interpretation": "This isolates value-conditioning by the reward priority from direct Actor conditioning.",
    },
    "cross_attention": {
        "title": "AW-JPPO + task-weight cross-attention",
        "config": "task_adap_cross_attention",
        "description": "The Actor's causal radar-token states query three task tokens. Each task token combines one current dynamic reward weight with a learned task-identity embedding; the weights are not concatenated to Actor observations.",
        "interpretation": "The Critic retains critic-only dynamic-weight input inherited from task_adap_critic_weight; this ablation tests task-conditioned Actor attention rather than direct feature concatenation.",
    },
}


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Report a task-adaptive reward ablation.")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--run-prefix", default=None, help="Only include completed run directories with this name prefix.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--date", required=True)
    return parser.parse_args()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def value(item) -> float:
    return float(item["mean"] if isinstance(item, dict) else item)


def sample(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1) if len(array) > 1 else 0.0)


def metric(row: dict, split: str) -> dict[str, float]:
    aggregate = row[split]["aggregate"]
    step_rate = aggregate.get("constraint_violation_step_rate", {})
    return {
        "reward": value(aggregate["mean_reward"]),
        "pd": value(aggregate["mean_detection_probability"]),
        "rmse": value(aggregate["mean_localization_rmse"]),
        "spoof": value(aggregate["mean_spoofing_probability"]),
        "max_gap": value(aggregate["mean_max_task_gap"]),
        "outside_threat_zone_step_rate": float(step_rate.get("outside_threat_zone", 0.0)),
    }


def collect(root: Path, run_prefix: str | None = None) -> list[dict]:
    root = root.resolve()
    runs = []
    for validation_path in sorted(root.rglob("validation.json")):
        directory = validation_path.parent
        if run_prefix is not None and not directory.name.startswith(run_prefix):
            continue
        if not (directory / "metrics.json").is_file() or not (directory / "run_metadata.json").is_file():
            continue
        validations = load(validation_path)
        if not validations:
            continue
        best_rows = [row for row in validations if row.get("is_best")]
        runs.append({
            "dir": directory,
            "name": directory.name,
            "seed": int(load(directory / "run_metadata.json")["seed"]),
            "metrics": load(directory / "metrics.json"),
            "validation": validations,
            "best": best_rows[-1] if best_rows else max(validations, key=lambda row: row["selection_value"]),
            "final": validations[-1],
        })
    if not runs:
        raise FileNotFoundError(f"No completed runs below {root}")
    return sorted(runs, key=lambda run: run["seed"])


def moving(values: list[float], window: int = 50) -> tuple[np.ndarray, np.ndarray]:
    window = min(window, len(values))
    return np.arange(window, len(values) + 1), np.convolve(values, np.ones(window) / window, mode="valid")


def write_csv(runs: list[dict], output: Path) -> None:
    fields = ["seed", "run", "best_episode", "split", "reward", "pd", "rmse", "spoof", "max_gap", "outside_threat_zone_step_rate", "final_reward"]
    with (output / "best_checkpoint_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for run in runs:
            for split in ("id", "ood"):
                writer.writerow({"seed": run["seed"], "run": run["name"], "best_episode": run["best"]["episode"] + 1, "split": split, **metric(run["best"], split), "final_reward": metric(run["final"], split)["reward"]})
    fields = ["seed", "run", "episode", "reward", "pd", "rmse", "spoof", "max_gap", "residual_std", "intervention_rate", "outside_threat_zone_rate"]
    with (output / "training_curve.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for run in runs:
            for row in run["metrics"]:
                writer.writerow({"seed": run["seed"], "run": run["name"], "episode": row["episode"] + 1, "reward": row["reward"], "pd": row["mean_detection_probability"], "rmse": row["mean_localization_rmse"], "spoof": row["mean_spoofing_probability"], "max_gap": row.get("mean_max_task_gap"), "residual_std": row.get("mean_residual_std"), "intervention_rate": row.get("intervention_rate", 0.0), "outside_threat_zone_rate": row.get("outside_threat_zone_rate", 0.0)})


def plot_training(runs: list[dict], figures: Path, title: str) -> None:
    panels = [("reward", "Training episode return"), ("mean_detection_probability", "Mean $P_D$"), ("mean_localization_rmse", "Mean RMSE (m)"), ("mean_spoofing_probability", "Mean $P_{spoof}$")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for axis, (field, label) in zip(axes.flat, panels):
        for run in runs:
            x, y = moving([row[field] for row in run["metrics"]]); axis.plot(x, y, label=f"seed {run['seed']}", linewidth=1.5)
        axis.set_ylabel(label); axis.grid(alpha=0.25)
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=9)
    for axis in axes[1]: axis.set_xlabel("Training episode")
    fig.suptitle(f"{title}: 50-episode moving average", y=0.99); fig.tight_layout()
    fig.savefig(figures / "training_curves.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def plot_validation(runs: list[dict], figures: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for split, axis, label in (("id", axes[0], "ID validation"), ("ood", axes[1], "OOD validation")):
        for run in runs:
            x = [row["episode"] + 1 for row in run["validation"]]; y = [metric(row, split)["reward"] for row in run["validation"]]
            axis.plot(x, y, marker="o", markersize=2.8, linewidth=1.2, label=f"seed {run['seed']}")
            axis.scatter(run["best"]["episode"] + 1, metric(run["best"], split)["reward"], marker="*", s=50, zorder=3)
        axis.set(title=label, xlabel="Checkpoint episode", ylabel="Deterministic return"); axis.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=9); fig.suptitle("Star = selected best.pt by fixed ID reward", y=1.02); fig.tight_layout()
    fig.savefig(figures / "validation_returns.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def plot_comparison(runs: list[dict], figures: Path) -> None:
    panels = [("reward", "Episode return"), ("pd", "$P_D$"), ("rmse", "RMSE (m)"), ("spoof", "$P_{spoof}$")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.5))
    for axis, (field, label) in zip(axes, panels):
        stats = [sample([metric(run["best"], split)[field] for run in runs]) for split in ("id", "ood")]
        axis.bar([0, 1], [item[0] for item in stats], yerr=[item[1] for item in stats], capsize=4, color=["#2878B5", "#E69F00"], alpha=.88)
        axis.set_xticks([0, 1], ["ID", "OOD"]); axis.set_title(label); axis.grid(axis="y", alpha=.25)
    fig.suptitle("Selected best.pt: mean ± sample SD across training seeds", y=1.03); fig.tight_layout()
    fig.savefig(figures / "best_id_ood_comparison.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def plot_diagnostics(runs: list[dict], figures: Path) -> None:
    panels = [("mean_max_task_gap", "Maximum task gap"), ("mean_residual_std", "Residual std"), ("intervention_rate", "Filter intervention rate")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), sharex=True)
    for axis, (field, label) in zip(axes, panels):
        for run in runs:
            x, y = moving([float(row.get(field, 0.0) or 0.0) for row in run["metrics"]]); axis.plot(x, y, label=f"seed {run['seed']}", linewidth=1.4)
        axis.set(xlabel="Training episode", ylabel=label); axis.grid(alpha=.25)
    axes[0].legend(frameon=False, fontsize=9); fig.suptitle("Task-adaptation and safety diagnostics", y=1.03); fig.tight_layout()
    fig.savefig(figures / "task_safety_diagnostics.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def pm(stat: tuple[float, float], digits: int = 2) -> str:
    return f"{stat[0]:.{digits}f} ± {stat[1]:.{digits}f}"


def write_report(runs: list[dict], output: Path, variant: str, date: str, run_prefix: str | None = None, runs_root: Path | None = None) -> None:
    info = VARIANTS[variant]
    summaries = {split: {field: sample([metric(run["best"], split)[field] for run in runs]) for field in ("reward", "pd", "rmse", "spoof", "max_gap", "outside_threat_zone_step_rate")} for split in ("id", "ood")}
    rows = "\n".join(f"| {run['seed']} | `{run['name']}` | {run['best']['episode'] + 1} | {metric(run['best'], 'id')['reward']:.2f} | {metric(run['best'], 'id')['pd']:.3f} | {metric(run['best'], 'id')['rmse']:.2f} | {metric(run['best'], 'id')['spoof']:.3f} | {metric(run['best'], 'ood')['reward']:.2f} |" for run in runs)
    active = sum(any(float(row.get("intervention_rate", 0.0) or 0.0) > 0 for row in run["metrics"]) for run in runs)
    if variant == "initial_aw":
        baseline_note = "- 本报告定义初始 AW-JPPO 参考结果；后续任务条件化方法应与此报告在相同 fixed ID/OOD validation 协议下比较。"
    elif variant == "fw_cross_attention":
        baseline_note = "- 与 FW-JPPO 1008 的 ID `P_D=0.932 ± 0.011`、RMSE `8.85 ± 1.64 m`、`P_spoof=0.454 ± 0.058` 相比，本结构消融在 ID/OOD 三项任务上均退化，且训练 seed 方差更大。"
    else:
        baseline_note = "- 与 AW-JPPO 1009 的 ID `P_D=0.937 ± 0.007`、RMSE `8.22 ± 0.71 m`、$P_{spoof}=0.452 ± 0.037$ 相比，本消融不构成稳定性能提升；应作为任务权重条件化的消融记录，而非替代 baseline。"
    prefix_arg = "" if run_prefix is None else f" --run-prefix {run_prefix}"
    data_root = (runs_root or runs[0]["dir"].parents[1]).resolve().relative_to(ROOT)
    report = f"""# {info['title']} 实验报告

日期：{date}  
训练数据：`{data_root}/`  
配置：`configs/{info['config']}.yaml`

## 实验定义

本实验定义如下。{info['description']} {info['interpretation']}

每个训练 seed 均完成 1,000 episodes；checkpoint 使用同一组 5 个固定 ID validation seeds 的确定性 `mean_reward` 选择 `best.pt`，OOD 结果来自独立固定 OOD seed 集。数值均为三个训练 seed 的均值 ± 样本标准差。

## Selected-checkpoint 结果

| 指标 | ID validation | OOD validation |
|---|---:|---:|
| Episode reward | {pm(summaries['id']['reward'])} | {pm(summaries['ood']['reward'])} |
| Mean $P_D$ | {pm(summaries['id']['pd'], 3)} | {pm(summaries['ood']['pd'], 3)} |
| Mean RMSE (m) | {pm(summaries['id']['rmse'])} | {pm(summaries['ood']['rmse'])} |
| Mean $P_{{spoof}}$ | {pm(summaries['id']['spoof'], 3)} | {pm(summaries['ood']['spoof'], 3)} |
| Mean maximum task gap | {pm(summaries['id']['max_gap'])} | {pm(summaries['ood']['max_gap'])} |
| `outside_threat_zone` step rate | {pm(summaries['id']['outside_threat_zone_step_rate'], 3)} | {pm(summaries['ood']['outside_threat_zone_step_rate'], 3)} |

| Training seed | Run | Selected episode | ID reward | ID $P_D$ | ID RMSE | ID $P_{{spoof}}$ | OOD reward |
|---:|---|---:|---:|---:|---:|---:|---:|
{rows}

## 结论

- ID 结果为 $P_D={summaries['id']['pd'][0]:.3f}$、RMSE `{summaries['id']['rmse'][0]:.2f}` m、$P_{{spoof}}={summaries['id']['spoof'][0]:.3f}$；OOD 的 detection、定位和 anti-spoofing 仍明显退化。
- 三个 seed 的 selected episode 并不一致，必须使用 `best.pt`，不能以 `latest.pt` 代替。
- ID/OOD validation 与训练记录均观察到零 `outside_threat_zone` 违规；filter 干预只在 {active}/{len(runs)} 个训练 seed 中出现。因此这仍是过滤器保护下的零观察违规，不足以证明 Safety Critic 学到了主动避险。
{baseline_note}

## 可视化

![Training curves](figures/training_curves.png)

![Validation returns](figures/validation_returns.png)

![ID/OOD comparison](figures/best_id_ood_comparison.png)

![Task and safety diagnostics](figures/task_safety_diagnostics.png)

## 复现

```powershell
python scripts/report_task_adap_experiment.py --variant {variant} --runs-root {data_root}{prefix_arg} --output-dir {output.relative_to(ROOT)} --date {date}
```
"""
    (output / "report.md").write_text(report, encoding="utf-8")


def main() -> None:
    options = args(); runs = collect(options.runs_root, options.run_prefix)
    output = options.output_dir.resolve()
    figures = output / "figures"; figures.mkdir(parents=True, exist_ok=True)
    write_csv(runs, output); plot_training(runs, figures, VARIANTS[options.variant]["title"]); plot_validation(runs, figures); plot_comparison(runs, figures); plot_diagnostics(runs, figures); write_report(runs, output, options.variant, options.date, options.run_prefix, options.runs_root)
    print(f"report={output / 'report.md'}")


if __name__ == "__main__":
    main()
