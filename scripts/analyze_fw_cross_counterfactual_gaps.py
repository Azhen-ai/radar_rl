"""Diagnose FW+cross-attention metrics with the frozen AW task requirements.

These gaps are post-hoc diagnostics only: FW+CA trained with a fixed reward
and therefore did not consume task gaps as reward, Actor input, or Critic
input.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "fw_cross_attention"
OUTPUT = ROOT / "reports" / "fw_cross_attention_counterfactual_gaps_20261022"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def moving(values: np.ndarray, window: int = 50) -> tuple[np.ndarray, np.ndarray]:
    return np.arange(window, len(values) + 1), np.convolve(values, np.ones(window) / window, mode="valid")


def gap(metrics: dict, requirements: dict[str, float], max_gap: float) -> tuple[float, float, float]:
    pd = float(metrics["mean_detection_probability"])
    rmse = float(metrics["mean_localization_rmse"])
    spoof = float(metrics["mean_spoofing_probability"])
    return (
        min(max_gap, max(0.0, requirements["detection"] - pd) / requirements["detection"]),
        min(max_gap, max(0.0, rmse - requirements["localization"]) / requirements["localization"]),
        min(max_gap, max(0.0, spoof - requirements["spoofing"]) / requirements["spoofing"]),
    )


def collect() -> tuple[list[dict], dict[str, float], float]:
    adaptive = yaml.safe_load((ROOT / "configs" / "task_adap.yaml").read_text(encoding="utf-8"))["reward"]["task_adaptive"]
    requirements, max_gap = adaptive["requirements"], float(adaptive["max_gap"])
    runs = []
    for metadata_path in sorted(RUNS.rglob("run_metadata.json")):
        directory = metadata_path.parent
        validation = load(directory / "validation.json")
        best_rows = [row for row in validation if row.get("is_best")]
        best = best_rows[-1] if best_rows else max(validation, key=lambda row: row["selection_value"])
        metrics = load(directory / "metrics.json")
        gaps = np.asarray([gap(row, requirements, max_gap) for row in metrics], dtype=float)
        runs.append({"seed": int(load(metadata_path)["seed"]), "name": directory.name, "best_episode": int(best["episode"]) + 1, "gaps": gaps})
    return sorted(runs, key=lambda item: item["seed"]), requirements, max_gap


def write_csv(runs: list[dict]) -> None:
    with (OUTPUT / "counterfactual_gap_per_episode.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "run", "episode", "gap_detection", "gap_localization", "gap_spoofing"]); writer.writeheader()
        for run in runs:
            for episode, values in enumerate(run["gaps"], start=1):
                writer.writerow({"seed": run["seed"], "run": run["name"], "episode": episode, "gap_detection": values[0], "gap_localization": values[1], "gap_spoofing": values[2]})


def plot(runs: list[dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for axis, run in zip(axes, runs):
        for index, (label, color) in enumerate((("detection", "#2878B5"), ("localization", "#E69F00"), ("spoofing", "#6F9E4B"))):
            x, y = moving(run["gaps"][:, index]); axis.plot(x, y, label=label, color=color, linewidth=1.6)
        axis.axvline(run["best_episode"], color="#444444", linestyle="--", linewidth=1, label="selected best")
        axis.set(title=f"seed {run['seed']}", xlabel="Training episode"); axis.grid(alpha=.25)
    axes[0].set_ylabel("Counterfactual task gap")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("FW + cross-attention: AW-requirement diagnostic gaps (50-episode moving average)", y=1.03)
    fig.tight_layout(); fig.savefig(OUTPUT / "figures" / "counterfactual_task_gaps.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def write_report(runs: list[dict], requirements: dict[str, float], max_gap: float) -> None:
    late = []
    for run in runs:
        values = run["gaps"][800:]
        late.append(f"| {run['seed']} | `{run['name']}` | `{values[:, 0].mean():.3f}` | `{values[:, 1].mean():.3f}` | `{values[:, 2].mean():.3f}` |")
    text = f"""# FW+cross-attention 的事后 task-gap 诊断

FW+CA 训练使用固定 reward `[0.4, 0.3, 0.3]`，没有定义 task requirement。因此其训练日志里的 `mean_task_gap_* = 0` 是设计使然，不能据此判断任务是否达标。

本报告仅将历史 episode-level 原始指标代入 AW 的冻结 requirements：$P_D\\geq {requirements['detection']}$、RMSE $\\leq {requirements['localization']}$ m、$P_{{spoof}}\\leq {requirements['spoofing']}$，并使用 `max_gap={max_gap:g}` 计算诊断 gap。它没有参与已经完成的训练、reward、Actor、Critic 或 checkpoint selection。

由于历史 `metrics.json` 只保存 episode mean，表中 gap 是由 episode mean 计算的近似诊断；它不等于训练时逐 step gap 的平均值。

## Late phase（episodes 801–1000）

| Seed | Run | $g_{{det}}$ | $g_{{loc}}$ | $g_{{spoof}}$ |
|---:|---|---:|---:|---:|
{chr(10).join(late)}

![Counterfactual gaps](figures/counterfactual_task_gaps.png)
"""
    (OUTPUT / "report.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True); (OUTPUT / "figures").mkdir(exist_ok=True)
    runs, requirements, max_gap = collect(); write_csv(runs); plot(runs); write_report(runs, requirements, max_gap)
    print(f"report={OUTPUT / 'report.md'}")


if __name__ == "__main__":
    main()
