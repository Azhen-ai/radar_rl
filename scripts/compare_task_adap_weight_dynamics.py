"""Compare logged dynamic reward weights across task-adaptation experiments."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "task_adap_weight_dynamics_comparison_20261022"
TASKS = (("detection", "#2878B5"), ("localization", "#E69F00"), ("spoofing", "#6F9E4B"))
EXPERIMENTS = (
    ("Initial AW (1009)", ROOT / "runs", "20261009-"),
    ("AW + context (1011)", ROOT / "runs" / "task_adap_context", "20261011-"),
    ("AW + Critic weight (1012)", ROOT / "runs" / "task_adap_critic_weight", "20261012-"),
    ("AW + cross-attention (1014)", ROOT / "runs" / "task_adap_cross_attention", "20261014-"),
)
PHASES = (("early (1–200)", 0, 199), ("late (801–1000)", 800, 999))


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def moving(values: np.ndarray, window: int = 50) -> tuple[np.ndarray, np.ndarray]:
    return np.arange(window, len(values) + 1), np.convolve(values, np.ones(window) / window, mode="valid")


def runs(root: Path, prefix: str) -> list[dict]:
    found = []
    for metadata_path in root.rglob("run_metadata.json"):
        directory = metadata_path.parent
        if directory.name.startswith(prefix) and (directory / "metrics.json").is_file():
            found.append({"seed": int(load(metadata_path)["seed"]), "name": directory.name, "metrics": load(directory / "metrics.json")})
    if len(found) != 3:
        raise RuntimeError(f"Expected 3 runs for {prefix}; found {len(found)}.")
    return sorted(found, key=lambda item: item["seed"])


def values(items: list[dict], field: str) -> np.ndarray:
    return np.asarray([[float(row[field]) for row in item["metrics"]] for item in items], dtype=float)


def write_csv(collected: dict[str, list[dict]]) -> list[dict]:
    rows = []
    for name, items in collected.items():
        for phase, start, end in PHASES:
            row = {"experiment": name, "phase": phase, "episode_start": start + 1, "episode_end": end + 1}
            for task, _ in TASKS:
                array = values(items, f"mean_reward_weight_{task}")[:, start : end + 1]
                row[f"weight_{task}_mean"] = float(array.mean())
                row[f"weight_{task}_seed_std"] = float(array.mean(axis=1).std(ddof=1))
                gaps = values(items, f"mean_task_gap_{task}")[:, start : end + 1]
                row[f"gap_{task}_mean"] = float(gaps.mean())
            rows.append(row)
    with (OUTPUT / "weight_gap_phase_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return rows


def plot(collected: dict[str, list[dict]]) -> None:
    fig, axes = plt.subplots(len(EXPERIMENTS), 2, figsize=(12, 12), sharex=True)
    for row_index, (name, _, _) in enumerate(EXPERIMENTS):
        items = collected[name]
        for column, (prefix, ylabel) in enumerate((("mean_reward_weight_", "Dynamic reward weight"), ("mean_task_gap_", "Task gap"))):
            axis = axes[row_index, column]
            for task, color in TASKS:
                array = values(items, f"{prefix}{task}")
                mean, std = array.mean(axis=0), array.std(axis=0, ddof=1)
                x, y = moving(mean)
                _, lower = moving(mean - std); _, upper = moving(mean + std)
                axis.plot(x, y, color=color, linewidth=1.5, label=task if row_index == 0 and column == 0 else None)
                axis.fill_between(x, lower, upper, color=color, alpha=.13)
            axis.grid(alpha=.25); axis.set_title(name if column == 0 else "")
            if column == 0: axis.set_ylabel(ylabel)
            else: axis.set_ylabel(ylabel)
            if row_index == len(EXPERIMENTS) - 1: axis.set_xlabel("Training episode")
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=3)
    fig.suptitle("Task-adaptation experiments: dynamic reward weights and task gaps (seed mean ± SD, 50-episode MA)", y=.995)
    fig.tight_layout(); fig.savefig(OUTPUT / "figures" / "dynamic_weight_gap_comparison.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def write_report(rows: list[dict]) -> None:
    late = [row for row in rows if row["phase"].startswith("late")]
    table = "\n".join(f"| {row['experiment']} | `{row['weight_detection_mean']:.3f} ± {row['weight_detection_seed_std']:.3f}` | `{row['weight_localization_mean']:.3f} ± {row['weight_localization_seed_std']:.3f}` | `{row['weight_spoofing_mean']:.3f} ± {row['weight_spoofing_seed_std']:.3f}` | `{row['gap_detection_mean']:.2f}, {row['gap_localization_mean']:.2f}, {row['gap_spoofing_mean']:.2f}` |" for row in late)
    text = f"""# 四组 task-adaptation 实验的 dynamic weight 演化比较

比较对象：初始 AW-1009、AW+task-context-1011、AW+Critic-weight-1012、AW+cross-attention-1014。每条线是同一版本三个训练 seed 的 episode mean，再取 50-episode moving average；阴影是训练 seed 标准差。

`dynamic reward weight` 是由 task gap softmax 生成的 reward 权重，也是 cross-attention 版本 task token 的数值输入。它不是 Actor 的输出任务融合权重，也不是内部 MultiheadAttention 的 attention score。

## Late phase（801–1000）平均值

| Version | $w_{{det}}$ | $w_{{loc}}$ | $w_{{spoof}}$ | gaps `[det, loc, spoof]` |
|---|---:|---:|---:|---:|
{table}

## 解读

- 所有 AW 版本均持续将最小权重给 detection：ID 场景中 detection 相对最容易满足，主要缺口落在 localization 与 spoofing。
- 初始 AW 的权重轨迹最稳定；加入 Actor task context 或 cross-attention 后，seed 间阴影明显变宽，表明不同 seed 会陷入不同的任务优先级状态。
- Critic-only weight 不改变 Actor condition，权重/gap 演化相对接近初始 AW；这与其任务指标退化较小相一致。
- cross-attention 后期 localization/spoofing 权重与 gap 都有较大 seed 方差。高权重伴随高 gap，而非 gap 随训练下降，说明“加大关注”未等价于“问题被解决”。

![Dynamic weight and gap comparison](figures/dynamic_weight_gap_comparison.png)
"""
    (OUTPUT / "report.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True); (OUTPUT / "figures").mkdir(exist_ok=True)
    collected = {name: runs(root, prefix) for name, root, prefix in EXPERIMENTS}
    rows = write_csv(collected); plot(collected); write_report(rows)
    print(f"report={OUTPUT / 'report.md'}")


if __name__ == "__main__":
    main()
