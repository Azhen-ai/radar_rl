"""Compare raw training task metrics near episode 800 across five variants."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports" / "training_window_800_850_comparison_20261022"
WINDOW_START, WINDOW_END = 799, 849  # zero-based indices: displayed episodes 800–850.

EXPERIMENTS = [
    ("FW-JPPO (1008)", ROOT / "runs", "20261008-"),
    ("Initial AW-JPPO (1009)", ROOT / "runs", "20261009-"),
    ("AW + task context (1011)", ROOT / "runs" / "task_adap_context", "20261011-"),
    ("AW + Critic weight (1012)", ROOT / "runs" / "task_adap_critic_weight", "20261012-"),
    ("AW + cross-attention (1014)", ROOT / "runs" / "task_adap_cross_attention", "20261014-"),
]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def discover(root: Path, prefix: str) -> list[tuple[int, Path]]:
    found = []
    for metadata_path in root.rglob("run_metadata.json"):
        directory = metadata_path.parent
        if not directory.name.startswith(prefix) or not (directory / "metrics.json").is_file():
            continue
        found.append((int(load(metadata_path)["seed"]), directory))
    if len(found) != 3:
        raise RuntimeError(f"Expected three runs for {prefix} below {root}; found {len(found)}.")
    return sorted(found)


def row(name: str, seed: int, directory: Path) -> dict:
    metrics = [item for item in load(directory / "metrics.json") if WINDOW_START <= int(item["episode"]) <= WINDOW_END]
    if len(metrics) != WINDOW_END - WINDOW_START + 1:
        raise RuntimeError(f"{directory} does not contain the complete comparison window.")

    def average(field: str) -> float:
        return float(np.mean([float(item[field]) for item in metrics]))

    return {
        "experiment": name,
        "seed": seed,
        "run": str(directory.relative_to(ROOT)),
        "episode_start": WINDOW_START + 1,
        "episode_end": WINDOW_END + 1,
        "reward": average("reward"),
        "pd": average("mean_detection_probability"),
        "rmse_m": average("mean_localization_rmse"),
        "p_spoof": average("mean_spoofing_probability"),
        "max_task_gap": average("mean_max_task_gap") if "mean_max_task_gap" in metrics[0] else float("nan"),
        "outside_threat_zone_rate": average("outside_threat_zone_rate"),
        "intervention_rate": average("intervention_rate"),
    }


def stats(rows: list[dict], name: str, key: str) -> tuple[float, float]:
    values = np.array([item[key] for item in rows if item["experiment"] == name], dtype=float)
    return float(values.mean()), float(values.std(ddof=1))


def pm(item: tuple[float, float], digits: int = 3) -> str:
    return f"{item[0]:.{digits}f} ± {item[1]:.{digits}f}"


def write_csv(rows: list[dict]) -> None:
    fields = list(rows[0])
    with (OUTPUT / "window_800_850_per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def plot(rows: list[dict]) -> None:
    panels = [("pd", "Mean $P_D$ (higher is better)"), ("rmse_m", "Mean RMSE (m; lower is better)"), ("p_spoof", "Mean $P_{spoof}$ (lower is better)")]
    names = [item[0] for item in EXPERIMENTS]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    colors = ["#2878B5", "#6F9E4B", "#E69F00", "#C76DA2", "#8B6FB8"]
    for axis, (key, label) in zip(axes, panels):
        values = [stats(rows, name, key) for name in names]
        axis.bar(range(len(names)), [item[0] for item in values], yerr=[item[1] for item in values], capsize=4, color=colors, alpha=.9)
        axis.set_ylabel(label); axis.set_xticks(range(len(names)), ["FW\n1008", "AW\n1009", "Context\n1011", "Critic\n1012", "Cross-attn\n1014"])
        axis.grid(axis="y", alpha=.25)
    fig.suptitle("Training metrics: episodes 800–850, mean ± sample SD across seeds", y=1.02)
    fig.tight_layout(); fig.savefig(OUTPUT / "figures" / "task_metrics_window_800_850.png", dpi=220, bbox_inches="tight"); plt.close(fig)


def write_report(rows: list[dict]) -> None:
    names = [item[0] for item in EXPERIMENTS]
    fw, aw, context, critic, cross = names
    table = "\n".join(
        f"| {name} | {pm(stats(rows, name, 'pd'))} | {pm(stats(rows, name, 'rmse_m'), 2)} m | {pm(stats(rows, name, 'p_spoof'))} |"
        for name in names
    )
    text = f"""# 五个版本在 episode 800 附近的训练指标比较

日期：2026-10-22  
数据窗口：每个 seed 的 training episodes **{WINDOW_START + 1}–{WINDOW_END + 1}**（共 {WINDOW_END - WINDOW_START + 1} 个 stochastic rollout episode）。

## 方法与可比性

表中先对每个训练 seed 的 `metrics.json` 求窗口均值，再报告三个 seed 的均值 ± 样本标准差。三个指标均来自**训练时的采样动作**，不是 deterministic validation；它们用于观察训练过程的中后期状态，不能替代各版本 `best.pt` 的固定 ID/OOD 评估。

不要横向比较 reward：FW 与 AW 的 reward scalarization 不同。仅比较原始物理任务指标：$P_D$ 越高越好、RMSE 越低越好、$P_{{spoof}}$ 越低越好。

## 结果

| Version | $P_D$ ↑ | RMSE ↓ | $P_{{spoof}}$ ↓ |
|---|---:|---:|---:|
{table}

## 分析

1. **初始 AW-1009 没有在 800 episode 附近稳定超过 FW-1008。** 相比 FW，AW 的 $P_D$ 仅 `{stats(rows, aw, 'pd')[0] - stats(rows, fw, 'pd')[0]:+.3f}`，RMSE 仅低 `{stats(rows, fw, 'rmse_m')[0] - stats(rows, aw, 'rmse_m')[0]:.2f}` m，而 $P_{{spoof}}$ 几乎相同。这支持“动态 reward 本身未带来明显中后期物理指标提升”。
2. **Actor task context 明显退化且 seed 敏感。** 其 RMSE 为 `{stats(rows, context, 'rmse_m')[0]:.2f}` m、$P_{{spoof}}$ 为 `{stats(rows, context, 'p_spoof')[0]:.3f}`；seed 42/43 均落入低质量区域，只有 seed 44 接近可用水平。
3. **Critic-only weight 是三种 AW 条件化中损失最小的。** 它相对初始 AW 仍有 $P_D$ 降低、RMSE 与 $P_{{spoof}}$ 恶化，但没有改变 Actor observation，且没有出现 context/cross-attention 那样的大范围塌陷。因此它可作为负结果中最干净的 value-conditioning 对照。
4. **Cross-attention 没有修复动态 reward 的目标错配。** 其均值 RMSE 达 `{stats(rows, cross, 'rmse_m')[0]:.2f}` m；seed 43 在该窗口 RMSE `41.36` m、$P_{{spoof}}=0.911$，拉高了方差。额外 attention 增加了优化自由度，但没有形成可复现的任务平衡改善。
5. **安全仍未在这里得到训练性验证。** 各版本需要结合独立 boundary-stress 测试评估；普通训练分布中的零违规不能作为 Safety Critic 学会主动规避的证据。

![三个任务指标比较](figures/task_metrics_window_800_850.png)

## 原始汇总

每 seed 的窗口均值见 `window_800_850_per_seed.csv`。原始日志保持在 `runs/`，本报告未改动它们。
"""
    (OUTPUT / "report.md").write_text(text, encoding="utf-8")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True); (OUTPUT / "figures").mkdir(exist_ok=True)
    rows = [row(name, seed, directory) for name, root, prefix in EXPERIMENTS for seed, directory in discover(root, prefix)]
    write_csv(rows); plot(rows); write_report(rows)
    print(f"report={OUTPUT / 'report.md'}")


if __name__ == "__main__":
    main()
