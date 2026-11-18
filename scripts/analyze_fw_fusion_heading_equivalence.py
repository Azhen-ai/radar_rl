"""Compare FW fusion checkpoints on identical states and physical directions."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import torch

from evaluate_checkpoint_curve import ROOT, load_agent
from radar_rl.geometry import lla_to_enu

RUNS = {42: "20261024-144924", 43: "20261024-153526", 44: "20261024-162121"}
EPISODES = (700, 975, 1000)


def heading(vector):
    norm = np.linalg.norm(vector, axis=-1, keepdims=True)
    return np.divide(vector, norm, out=np.zeros_like(vector), where=norm > 1e-12), norm[..., 0]


def angle(a, b):
    if np.linalg.norm(a) <= 1e-12 or np.linalg.norm(b) <= 1e-12:
        return float("nan")
    return float(np.degrees(np.arccos(np.clip(a @ b, -1., 1.))))


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, name):
    values = np.asarray([row[name] for row in rows], dtype=float)
    valid = values[np.isfinite(values)]
    return {"mean": float(valid.mean()) if len(valid) else None,
            "median": float(np.median(valid)) if len(valid) else None,
            "p95": float(np.percentile(valid, 95)) if len(valid) else None,
            "valid": int(len(valid)), "undefined": int(len(values) - len(valid))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs/fw_fusion_autoregressive/fw_fusion_autoregressive")
    parser.add_argument("--manifest", type=Path, default=ROOT / "reports/测试/fw_fusion_force_full_step_test/test_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/测试/fw_fusion_heading_equivalence")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", help="Optional smaller smoke set; default manifest 30 seeds.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride must be positive")
    torch.set_num_threads(1)
    seeds = args.seeds or json.loads(args.manifest.read_text(encoding="utf-8"))["seeds"]
    checkpoints = {}
    for seed, run in RUNS.items():
        for ep in EPISODES:
            path = args.runs_root / run / "checkpoints" / f"episode_{ep:06d}.pt"
            checkpoints[(seed, ep)] = path.resolve(strict=True)
    bank = []
    for source in RUNS:
        agent, env, _ = load_agent(checkpoints[(source, 700)], args.device, None)
        for scene in seeds:
            state = env.reset(seed=scene, joint=True)
            t = 0
            while True:
                if t % args.stride == 0:
                    bank.append(dict(source=source, scene=scene, step=t,
                                     observation=state.policy_observations.copy(),
                                     directions=state.physical_directions.copy(),
                                     context=state.global_state.copy(),
                                     task_weights=None if state.task_weights is None else state.task_weights.copy(),
                                     position=lla_to_enu(state.detector_positions, state.reference_lla).copy(),
                                     target=state.target_position_enu.copy(),
                                     threat_radius=state.threat_radius_m,
                                     distance=state.action_distances_m.copy()))
                with torch.no_grad():
                    moves, _ = agent.act_with_details(state, deterministic=True, movement_fraction_override=1.)
                state, _, terminated, truncated, _ = env.step(moves, joint=True)
                t += 1
                if terminated or truncated:
                    break
        print(f"Collected source {source}: {len(bank)} cumulative states", flush=True)
    obs = np.stack([s["observation"] for s in bank])
    dirs = np.stack([s["directions"] for s in bank])
    contexts = np.stack([s["context"] for s in bank])
    tw = None if bank[0]["task_weights"] is None else np.stack([s["task_weights"] for s in bank])
    results = {}
    safety_filter = agent.safety_filter
    for key, path in checkpoints.items():
        agent, _, _ = load_agent(path, args.device, None)
        actor = agent.policy.actor
        chunks = []
        with torch.no_grad():
            for start in range(0, len(bank), 64):
                end = start + 64
                kw = {}
                if actor.global_context_dim:
                    kw["global_context"] = torch.as_tensor(contexts[start:end], dtype=torch.float32, device=args.device)
                if actor.task_cross_attention:
                    kw["task_weights"] = torch.as_tensor(tw[start:end], dtype=torch.float32, device=args.device)
                chunks.append(actor.mean_actions(torch.as_tensor(obs[start:end], dtype=torch.float32, device=args.device),
                                                  torch.as_tensor(dirs[start:end].reshape(-1, 3, 6), dtype=torch.float32, device=args.device),
                                                  **kw).cpu().numpy())
        actions = np.concatenate(chunks)
        base = (actions[..., :3, None] * dirs).sum(axis=2)
        pure, base_norm = heading(base)
        complete, full_norm = heading(base + agent.residual_scale * actions[..., 3:5])
        executed = np.empty_like(complete)
        for i, state in enumerate(bank):
            requested = state["position"].copy()
            requested[:, :2] += complete[i] * state["distance"][:, None]
            if safety_filter is not None:
                requested = safety_filter.filter(state["position"], requested,
                                                 state["target"], state["threat_radius"]).destinations_enu
            executed[i] = requested[:, :2] - state["position"][:, :2]
        results[key] = dict(weights=actions[..., :3], residual=actions[..., 3:5], pure=pure,
                            full=complete, base_norm=base_norm, full_norm=full_norm,
                            executed=executed)
        print(f"Inferred seed {key[0]} episode {key[1]}", flush=True)
    rows, summary = [], []
    rng = np.random.default_rng(20261116)
    for ep in EPISODES:
        for left, right in ((42, 43), (42, 44), (43, 44)):
            a, b = results[(left, ep)], results[(right, ep)]
            for i, state in enumerate(bank):
                for radar in range(3):
                    requested_angle = angle(a["full"][i, radar], b["full"][i, radar])
                    rows.append(dict(episode=ep, left_seed=left, right_seed=right,
                        source_seed=state["source"], scene_seed=state["scene"], step=state["step"], radar=radar + 1,
                        weight_l2=float(np.linalg.norm(a["weights"][i, radar] - b["weights"][i, radar])),
                        pure_angle_deg=angle(a["pure"][i, radar], b["pure"][i, radar]),
                        full_angle_deg=requested_angle,
                        residual_l2=float(np.linalg.norm(a["residual"][i, radar] - b["residual"][i, radar])),
                        full_step_destination_gap_m=float(state["distance"][radar] * np.linalg.norm(a["full"][i, radar] - b["full"][i, radar])),
                        executed_displacement_gap_m=float(np.linalg.norm(a["executed"][i, radar] - b["executed"][i, radar])),
                        left_base_norm=float(a["base_norm"][i, radar]), right_base_norm=float(b["base_norm"][i, radar]),
                        left_full_norm=float(a["full_norm"][i, radar]), right_full_norm=float(b["full_norm"][i, radar])))
            for source in RUNS:
                subset = [r for r in rows if r["episode"] == ep and r["left_seed"] == left and r["right_seed"] == right and r["source_seed"] == source]
                vals = np.asarray([r["full_angle_deg"] for r in subset], dtype=float)
                per_scene = np.asarray([np.nanmean([r["full_angle_deg"] for r in subset if r["scene_seed"] == s]) for s in seeds])
                boot = per_scene[rng.integers(len(seeds), size=(5000, len(seeds)))].mean(1)
                summary.append(dict(episode=ep, left_seed=left, right_seed=right, source_seed=source,
                    samples=len(subset), weight_l2=summarize(subset, "weight_l2"),
                    pure_angle_deg=summarize(subset, "pure_angle_deg"),
                    full_angle_deg=summarize(subset, "full_angle_deg"),
                    executed_displacement_gap_m=summarize(subset, "executed_displacement_gap_m"),
                    full_step_destination_gap_m=summarize(subset, "full_step_destination_gap_m"),
                    angle_under_1_deg=float(np.nanmean(vals < 1)),
                    angle_under_5_deg=float(np.nanmean(vals < 5)),
                    angle_under_10_deg=float(np.nanmean(vals < 10)),
                    full_angle_scene_bootstrap_95ci=np.quantile(boot, [.025, .975]).tolist()))
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "per_state.csv", rows)
    (output / "summary.json").write_text(json.dumps(dict(checkpoints={f"{k[0]}_{k[1]}":str(p) for k,p in checkpoints.items()},
        state_count=len(bank), source_seeds=list(RUNS), scene_seeds=seeds, stride=args.stride,
        full_step=True, comparisons=summary), indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} comparisons to {output}", flush=True)


if __name__ == "__main__":
    main()
