"""Visualize logged dynamic reward weights for a task-adaptive experiment."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNS_ROOT = ROOT / "runs" / "task_adap_cross_attention"
OUTPUT = ROOT / "reports" / "task_adap_cross_attention_weight_dynamics_20261022"
TASKS = (("detection", "#2878B5"), ("localization", "#E69F00"), ("spoofing", "#6F9E4B"))
PHASES = (("early (1–200)", 0, 199), ("middle (401–600)", 400, 599), ("late (801–1000)", 800, 999))


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def moving(values: list[float], window: int = 50) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    return np.arange(window, len(values) + 1), np.convolve(values, np.ones(window) / window, mode="valid")


def collect() -> list[dict]:
    runs = []
    for metadata_path in sorted(RUNS_ROOT.rglob("run_metadata.json")):
        directory = metadata_path.parent
        metrics_path, validation_path = directory / "metrics.json", directory / "validation.json"
        if not metrics_path.is_file() or not validation_path.is_file():
            continue
        metadata, validation = load(metadata_path), load(validation_path)
        best_rows = [row for row in validation if row.get("is_best")]
        runs.append({"seed": int(metadata["seed"]), "name": directory.name, "metrics": load(metrics_path), "best_episode": (best_rows[-1] if best_rows else max(validation, key=lambda row: row["selection_value"]))["episode"] + 1})
    if len(runs) != 3:
        raise RuntimeError(f"Expected 3 cross-attention runs under {RUNS_ROOT}, found {len(runs)}.")
    return sorted(runs, key=lambda item: item["seed"])


def write_csv(runs: list[dict]) -> list[dict]:
    rows = []
    for run in runs:
        for phase, start, end in PHASES:
            metrics = run["metrics"][start : end + 1]
            record = {"seed": run["seed"], "run": run["name"], "phase": phase, "episode_start": start + 1, "episode_end": end + 1}
            for task, _ in TASKS:
                record[f"weight_{task}"] = float(np.mean([row[f"mean_reward_weight_{task}"] for row in metrics]))
                record[f"gap_{task}"] = float(np.mean([row[f"mean_task_gap_{task}"] for row in metrics]))
                record[f"component_{task}"] = float(np.mean([row[f"mean_reward_component_{task}"] for row in metrics]))
            rows.append(record)
    with (OUTPUT / "phase_weight_gap_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return rows


def plot(runs: list[dict]) -> None:
    fig, axes = plt.subplots(3, len(runs), figsize=(15, 9), sharex=True)
    labels = ("Dynamic reward weight", "Task gap", "Reward component")
    prefixes = ("mean_reward_weight_", "mean_task_gap_", "mean_reward_component_")
    for column, run in enumerate(runs):
        for row_index, (label, prefix) in enumerate(zip(labels, prefixes)):
            axis = axes[row_index, column]
            for task, color in TASKS:
                x, y = moving([entry[f"{prefix}{task}"] for entry in run["metrics"]])
                axis.plot(x, y, label=task if column == 0 else None, color=color, linewidth=1.5)
            axis.axvline(run["best_episode"], color="#444444", linestyle="--", linewidth=1.0, label="selected best" if column == 0 and row_index == 0 else None)
            axis.grid(alpha=.25); axis.set_title(f"seed {run['seed']}" if row_index == 0 else "")
            if column == 0: axis.set_ylabel(label)
            if row_index == 2: axis.set_xlabel("Training episode")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("AW + cross-attention: task-token dynamic weights and task diagnostics (50-episode moving average)", y=.995)
    fig.tight_layout(); fig.savefig(OUTPUT / "figures" / "dynamic_weight_gap_component_evolution.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def write_report(runs: list[dict], rows: list[dict]) -> None:
    late = [row for row in rows if row["phase"].startswith("late")]
    lines = "\n".join(f"| {row['seed']} | `{row['run']}` | `{row['weight_detection']:.3f}, {row['weight_localization']:.3f}, {row['weight_spoofing']:.3f}` | `{row['gap_detection']:.3f}, {row['gap_localization']:.3f}, {row['gap_spoofing']:.3f}` |" for row in late)
    text = f"""# AW + cross-attention 的 dynamic weight 演化

对象：`runs/task_adap_cross_attention/` 的 seeds 42、43、44。  
图中每条线为训练采样 episode 内的 step-average，再取 50-episode moving average；虚线为该 seed 以固定 ID reward 选出的 `best.pt`。

## 可观察的量

图中第一行是 task token 的数值输入：`[w_detection, w_localization, w_spoofing]`。它们由 task-adaptive reward 的 gap softmax 产生，并随 transition 存入 PPO rollout buffer。第二行是产生这些权重的 task gaps；第三行是各归一化 reward component（detection=`P_D`，localization=`1/(1+RMSE/100)`，spoofing=`1-P_spoof`）。

这**不是** MultiheadAttention 内部的 QK attention score：历史训练没有保存该张量，且实现中 `need_weights=False`。要观察每个 radar token 对三个 task token 的注意力，必须在下一次训练/评估时显式记录 attention map。

## Late phase（episodes 801–1000）

| Seed | Run | 平均 dynamic weights `[det, loc, spoof]` | 平均 gaps `[det, loc, spoof]` |
|---:|---|---|---|
{lines}

## 读图要点

- 若某项 gap 上升，其 dynamic weight 通常会升高；但这是 softmax 的**相对重分配**，并不保证该项原始指标随后改善。
- 特别应关注 seed 43：其 localization/spoofing gap 长期偏大，权重在两者之间重分配，但 RMSE 与 $P_{{spoof}}$ 并未收敛。这是动态 scalar reward 没能稳定解决任务缺口的直接训练过程证据。
- seed 44 的 selected best 很早，后续 weight/gap 曲线若持续恶化，说明保存 `best.pt` 的必要性，而非模型后期仍在单调学习。

![Dynamic weights, gaps, and components](figures/dynamic_weight_gap_component_evolution.png)
"""
    (OUTPUT / "report.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True); (OUTPUT / "figures").mkdir(exist_ok=True)
    runs = collect(); rows = write_csv(runs); plot(runs); write_report(runs, rows)
    print(f"report={OUTPUT / 'report.md'}")


if __name__ == "__main__":
    main()
