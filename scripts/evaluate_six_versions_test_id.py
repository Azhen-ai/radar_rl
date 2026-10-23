"""Independent, diverse Test-ID evaluation for the six completed agents.

The test target positions stay inside the training target disc.  This script
never selects checkpoints: it evaluates each already-frozen ``best.pt`` using
deterministic actions only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar_rl.environment import RadarEnvironment
from radar_rl.geometry import lla_to_enu
from train_jointppo import build_agent


VERSIONS = {
    "FW-JPPO": [
        "runs/20261008-172250/20261008-172250/best.pt",
        "runs/20261008-180509/20261008-180509/best.pt",
        "runs/20261008-184735/20261008-184735/best.pt",
    ],
    "AW-JPPO": [
        "runs/20261009-213015/20261009-213015/best.pt",
        "runs/20261009-221424/20261009-221424/best.pt",
        "runs/20261009-225833/20261009-225833/best.pt",
    ],
    "AW+context": [
        "runs/task_adap_context/task_adap_context/20261011-200845/best.pt",
        "runs/task_adap_context/task_adap_context/20261011-205244/best.pt",
        "runs/task_adap_context/task_adap_context/20261011-213650/best.pt",
    ],
    "AW+critic-weight": [
        "runs/task_adap_critic_weight/task_adap_critic_weight/20261012-175608/best.pt",
        "runs/task_adap_critic_weight/task_adap_critic_weight/20261012-184028/best.pt",
        "runs/task_adap_critic_weight/task_adap_critic_weight/20261012-192452/best.pt",
    ],
    "AW+cross-attention": [
        "runs/task_adap_cross_attention/20261014-192304/20261014-192304/best.pt",
        "runs/task_adap_cross_attention/20261014-201352/20261014-201352/best.pt",
        "runs/task_adap_cross_attention/20261014-210419/20261014-210419/best.pt",
    ],
    "FW+cross-attention": [
        "runs/fw_cross_attention/20261022-134140/best.pt",
        "runs/fw_cross_attention/20261022-143144/best.pt",
        "runs/fw_cross_attention/20261022-152059/best.pt",
    ],
}

RANDOM_TEST_SEEDS = list(range(31001, 31031))
STRATIFIED_CANDIDATE_SEEDS = range(32000, 60000)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda", help="Inference device (cuda by default).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "six_version_test_id_20261023")
    parser.add_argument("--skip-stratified", action="store_true", help="Only run the 30-scene IID Test-ID set.")
    return parser.parse_args()


def load_agent(path: Path, device: str):
    if not path.is_file():
        raise FileNotFoundError(path)
    saved = torch.load(path, map_location=device)
    config = saved.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{path} has no embedded config.")
    env = RadarEnvironment(config)
    agent = build_agent(config, env.reset(seed=0, joint=True), device)
    agent.policy.actor.load_state_dict(saved["actor"])
    agent.policy.critic.load_state_dict(saved["critic"])
    if agent.policy.safety_critic is not None:
        agent.policy.safety_critic.load_state_dict(saved["safety_critic"])
        agent.policy.safety_critic.eval()
    agent.residual_scale = float(saved.get("residual_scale", agent.residual_scale))
    agent.policy.actor.eval(); agent.policy.critic.eval()
    return agent, env, config, int(saved.get("episode", -1)) + 1


def target_descriptor(config: dict, seed: int) -> dict:
    env = RadarEnvironment(config)
    state = env.reset(seed=seed, joint=True)
    center = np.asarray(config["environment"]["target_spawn_center_enu"], dtype=float)
    relative = state.target_position_enu[:2] - center[:2]
    radius = float(np.linalg.norm(relative))
    angle = float(np.mod(np.arctan2(relative[1], relative[0]), 2 * np.pi))
    max_radius = float(config["environment"]["target_spawn_radius"])
    return {"seed": seed, "target_e_m": float(state.target_position_enu[0]), "target_n_m": float(state.target_position_enu[1]),
            "radius_m": radius, "angle_deg": float(np.degrees(angle)), "radius_fraction": radius / max_radius}


def stratified_test_set(config: dict) -> list[dict]:
    """One target per 3 equal-distance rings x 12 equal-angle sectors."""
    chosen: dict[tuple[int, int], dict] = {}
    for seed in STRATIFIED_CANDIDATE_SEEDS:
        row = target_descriptor(config, seed)
        ring = min(int(row["radius_fraction"] * 3), 2)
        sector = min(int(row["angle_deg"] / 30.0), 11)
        chosen.setdefault((ring, sector), row | {"suite": "stratified", "ring": ring, "sector": sector})
        if len(chosen) == 36:
            break
    if len(chosen) != 36:
        raise RuntimeError("Could not build all 36 Test-ID strata.")
    return [chosen[key] for key in sorted(chosen)]


def rollout(agent, env: RadarEnvironment, seed: int, *, save_trajectory: bool = False) -> tuple[dict, dict | None]:
    state = env.reset(seed=seed, joint=True)
    initial_target = state.target_position_enu.copy()
    reference = state.reference_lla.copy()
    positions = [lla_to_enu(state.detector_positions, reference)]
    steps: list[dict] = []
    rewards: list[float] = []; pds: list[float] = []; rmses: list[float] = []; spoofs: list[float] = []
    interventions = 0; threat_violations = 0
    while True:
        with torch.no_grad():
            actions, policy_step = agent.act_with_details(state, deterministic=True)
        state, reward, terminated, truncated, info = env.step(actions, joint=True)
        metrics = info["metrics"]
        rewards.append(float(reward)); pds.append(float(metrics["detection_probability"])); rmses.append(float(metrics["localization_rmse"])); spoofs.append(float(metrics["spoofing_probability"]))
        interventions += int(policy_step.intervention)
        threat_violations += int("outside_threat_zone" in info["violated_constraints"])
        if save_trajectory:
            positions.append(lla_to_enu(state.detector_positions, reference))
            steps.append({"reward": float(reward), "pd": pds[-1], "rmse": rmses[-1], "pspoof": spoofs[-1], "intervention": bool(policy_step.intervention)})
        if terminated or truncated:
            break
    result = {"scene_seed": seed, "return": float(sum(rewards)), "steps": len(rewards), "mean_pd": float(np.mean(pds)),
              "mean_rmse_m": float(np.mean(rmses)), "mean_pspoof": float(np.mean(spoofs)), "terminated": bool(terminated),
              "intervention_rate": interventions / max(len(rewards), 1), "outside_threat_zone_rate": threat_violations / max(len(rewards), 1)}
    trajectory = None if not save_trajectory else {"target": initial_target, "positions": np.asarray(positions), "steps": steps, "threat_radius_m": float(state.threat_radius_m)}
    return result, trajectory


def plot_summary(agent_summary: pd.DataFrame, output: Path) -> None:
    metrics = [("mean_pd", "$P_D$ (higher is better)"), ("mean_rmse_m", "RMSE (m, lower is better)"), ("mean_pspoof", "$P_{spoof}$ (lower is better)")]
    versions = list(VERSIONS)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for axis, (metric, label) in zip(axes, metrics):
        data = agent_summary.groupby("version")[metric].agg(["mean", "std"]).reindex(versions)
        axis.bar(np.arange(len(versions)), data["mean"], yerr=data["std"].fillna(0), capsize=4, color="#4C78A8")
        axis.set(title=label, xticks=np.arange(len(versions)), xticklabels=versions)
        axis.tick_params(axis="x", rotation=38, labelsize=8); axis.grid(axis="y", alpha=.25)
    fig.suptitle("Independent Test-ID: mean ± sample SD across three training seeds", y=1.02)
    fig.tight_layout(); fig.savefig(output, dpi=220, bbox_inches="tight"); plt.close(fig)


def plot_trajectory(version: str, trajectory: dict, output: Path) -> None:
    positions = trajectory["positions"]; target = trajectory["target"]; steps = trajectory["steps"]; x = np.arange(1, len(steps) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for radar in range(positions.shape[1]):
        axes[0].plot(positions[:, radar, 0] / 1000, positions[:, radar, 1] / 1000, color=colors[radar], label=f"Radar {radar + 1}")
        axes[0].scatter(*(positions[0, radar, :2] / 1000), color=colors[radar], s=30)
        axes[0].scatter(*(positions[-1, radar, :2] / 1000), color=colors[radar], s=48, marker="X")
    axes[0].scatter(target[0] / 1000, target[1] / 1000, marker="*", s=150, color="crimson", label="Target", zorder=5)
    axes[0].add_patch(Circle((target[0] / 1000, target[1] / 1000), trajectory["threat_radius_m"] / 1000, fill=False, ls="--", color="crimson", label="Threat boundary"))
    axes[0].set(title="Deterministic radar trajectories", xlabel="East (km)", ylabel="North (km)"); axes[0].set_aspect("equal"); axes[0].grid(alpha=.25); axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(x, [s["pd"] for s in steps], label="$P_D$", color="#2878B5")
    axes[1].plot(x, [s["pspoof"] for s in steps], label="$P_{spoof}$", color="#E69F00")
    right = axes[1].twinx(); right.plot(x, [s["rmse"] for s in steps], label="RMSE", color="#009E73")
    axes[1].set(title="Three task metrics by step", xlabel="Step", ylabel="Probability"); right.set_ylabel("RMSE (m)"); axes[1].grid(alpha=.25)
    lines, labels = axes[1].get_legend_handles_labels(); rlines, rlabels = right.get_legend_handles_labels(); axes[1].legend(lines + rlines, labels + rlabels, frameon=False)
    fig.suptitle(f"{version}: representative Test-ID trajectory", y=1.02); fig.tight_layout(); fig.savefig(output, dpi=220, bbox_inches="tight"); plt.close(fig)


def write_report(output: Path, agent_summary: pd.DataFrame, manifest: dict, representative: dict) -> None:
    rows = []
    for version in VERSIONS:
        table = agent_summary[agent_summary.version == version]
        rows.append(f"| {version} | {table.mean_pd.mean():.3f} ± {table.mean_pd.std(ddof=1):.3f} | {table.mean_rmse_m.mean():.2f} ± {table.mean_rmse_m.std(ddof=1):.2f} | {table.mean_pspoof.mean():.3f} ± {table.mean_pspoof.std(ddof=1):.3f} |")
    (output / "report.md").write_text("""# Six-version independent Test-ID evaluation

All models are their pre-existing `best.pt` checkpoints. Actions are deterministic. No test scene is used for training, validation, or checkpoint selection.

Test-ID contains 30 IID fixed seeds plus a 36-scene stratified coverage set (three target-distance rings × twelve target-bearing sectors), all inside the original target-spawn disc. The table first averages each model over all 66 scenes, then reports mean ± sample SD across the three training seeds.

| Version | $P_D$ ↑ | RMSE (m) ↓ | $P_{spoof}$ ↓ |
|---|---:|---:|---:|
""" + "\n".join(rows) + """

![Aggregate metrics](figures/test_id_metrics.png)

## Representative trajectories

For each version, the displayed checkpoint is the training seed whose mean Test-ID return is closest to that version's three-seed mean. Every plot uses the identical representative Test-ID scene, recorded in `test_manifest.json`; this selection is automatic and is not a best-case visualisation.
""" + "\n".join(f"\n![{version}](figures/trajectory_{version.replace('+', '_').replace('-', '_')}.png)" for version in VERSIONS) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA unavailable; Test-ID evaluation falls back to CPU.", flush=True)
        args.device = "cpu"
    output = args.output_dir.resolve(); figures = output / "figures"; figures.mkdir(parents=True, exist_ok=True)
    first_path = ROOT / next(iter(VERSIONS.values()))[0]
    _, _, reference_config, _ = load_agent(first_path, args.device)
    iid = [target_descriptor(reference_config, seed) | {"suite": "iid", "ring": None, "sector": None} for seed in RANDOM_TEST_SEEDS]
    stratified = [] if args.skip_stratified else stratified_test_set(reference_config)
    scenes = iid + stratified
    representative_seed = stratified[18]["seed"] if stratified else iid[0]["seed"]
    manifest = {"iid_seeds": RANDOM_TEST_SEEDS, "scenes": scenes, "representative_seed": representative_seed,
                "protocol": "deterministic best.pt; Test-ID only; target remains inside original spawn disc"}
    (output / "test_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []; loaded: dict[tuple[str, int], tuple] = {}
    for version, paths in VERSIONS.items():
        for index, relative in enumerate(paths):
            agent, env, _, selected_episode = load_agent(ROOT / relative, args.device)
            loaded[(version, index)] = (agent, env)
            for scene in scenes:
                result, _ = rollout(agent, env, int(scene["seed"]))
                rows.append({"version": version, "training_seed_index": index, "checkpoint": relative, "selected_episode": selected_episode, **scene, **result})
            print(f"completed {version}, training-seed index {index}", flush=True)
    per_scene = pd.DataFrame(rows); per_scene.to_csv(output / "per_scene_metrics.csv", index=False)
    agent_summary = per_scene.groupby(["version", "training_seed_index", "checkpoint", "selected_episode"], as_index=False)[["return", "mean_pd", "mean_rmse_m", "mean_pspoof", "terminated", "intervention_rate", "outside_threat_zone_rate"]].mean()
    agent_summary.to_csv(output / "per_agent_summary.csv", index=False)
    plot_summary(agent_summary, figures / "test_id_metrics.png")
    representative = {}
    for version in VERSIONS:
        choices = agent_summary[agent_summary.version == version].copy()
        selected = choices.iloc[(choices["return"] - choices["return"].mean()).abs().argmin()]
        index = int(selected.training_seed_index); agent, env = loaded[(version, index)]
        _, trajectory = rollout(agent, env, representative_seed, save_trajectory=True)
        slug = version.replace("+", "_").replace("-", "_")
        plot_trajectory(version, trajectory, figures / f"trajectory_{slug}.png")
        representative[version] = {"training_seed_index": index, "checkpoint": str(selected.checkpoint), "scene_seed": representative_seed}
    (output / "representative_models.json").write_text(json.dumps(representative, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(output, agent_summary, manifest, representative)
    print(f"report={output / 'report.md'}")


if __name__ == "__main__":
    main()
