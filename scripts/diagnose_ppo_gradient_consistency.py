"""Frozen-checkpoint, independent-rollout diagnostics of PPO output gradients.

Run from the repository root. See docs/PPO_GRADIENT_CONSISTENCY.md for protocol,
commands and interpretation. No optimizer steps or checkpoint writes occur.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

from evaluate_checkpoint_curve import ROOT, load_agent
from train_jointppo import safety_setting, setting
from radar_rl.algorithms.JointPPO import JointRolloutBuffer
from radar_rl.algorithms.JointPPO.trainer import _actor_groups


HEADS = ("weight_head", "directional_mean_head", "movement_mean_head",
         "directional_std_head", "movement_std_head")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def collect(agent, env, episode_seeds):
    buffer = JointRolloutBuffer(float(setting(env.config, "gamma", .99)),
                                float(setting(env.config, "gae_lambda", .95)))
    episodes, ends = [], []
    for scene_seed, action_seed in episode_seeds:
        random.seed(action_seed)
        np.random.seed(action_seed)
        torch.manual_seed(action_seed)
        state = env.reset(seed=scene_seed, joint=True)
        total, steps = 0., 0
        while True:
            with torch.no_grad():
                actions, details = agent.act_with_details(state, deterministic=False)
            next_state, reward, terminated, truncated, _ = env.step(actions, joint=True)
            done = terminated or truncated
            buffer.add(state.policy_observations,
                       state.physical_directions.reshape(len(actions), -1),
                       details.actions, details.log_probs, reward, details.value, done,
                       global_state=state.global_state, task_weights=state.task_weights,
                       safe_action=details.safe_actions, intervention=details.intervention,
                       correction_m=details.correction_m)
            total += float(reward)
            steps += 1
            state = next_state
            if done:
                break
        ends.append(len(buffer))
        episodes.append(dict(scene_seed=scene_seed, action_seed=action_seed,
                             reward=total, steps=steps, terminated=bool(terminated)))
    # Exactly match training: both termination and time limit end GAE, no bootstrap.
    buffer.compute_returns_and_advantages()
    buffer.compute_safety_labels(int(safety_setting(env.config, "risk_horizon_steps", 1)))
    return buffer.as_tensors("cpu"), ends, episodes


def prepare_batch(tensors, count):
    batch = {key: value[:count] for key, value in tensors.items()}
    raw = batch["advantages"]
    batch["normalized_advantages"] = (raw - raw.mean()) / (raw.std(unbiased=False) + 1e-8)
    return batch


def objective(actor, batch, clip_ratio, chunk_size, parameters=()):
    """Return ascent gradient and mean clipped surrogate; chunking is exact.

    Normalization and the unfiltered-count denominator are batch-wide, never
    chunk-wide. Entropy, safety losses, clipping of gradients and Adam excluded.
    """
    device = next(actor.parameters()).device
    size = len(batch["actions"])
    valid_count = int((~batch["interventions"]).sum())
    grads = [torch.zeros_like(p) for p in parameters]
    total, kl, replay_error = 0., 0., 0.
    if not valid_count:
        return grads, dict(objective=0., valid_count=0, approx_kl=0., replay_logprob_max_error=0.)
    with torch.set_grad_enabled(bool(parameters)):
        for start in range(0, size, chunk_size):
            part = {key: value[start:start + chunk_size].to(device) for key, value in batch.items()}
            mask = ~part["interventions"]
            if not mask.any():
                continue
            logp, _, _, _ = actor.evaluate_actions(
                part["observations"], part["physical_directions"], part["actions"],
                task_weights=part.get("task_weights"), global_context=part.get("global_states"))
            delta = logp.sum(-1)[mask] - part["old_log_probs"][mask]
            ratio = delta.exp()
            advantage = part["normalized_advantages"][mask]
            loss = torch.minimum(ratio * advantage,
                                 ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * advantage).sum() / valid_count
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO objective; inspect checkpoint/action probabilities.")
            total += float(loss.detach())
            kl += float((ratio - 1 - delta).detach().sum()) / valid_count
            replay_error = max(replay_error, float(delta.detach().abs().max()))
            if parameters:
                values = torch.autograd.grad(loss, parameters)
                for accumulator, value in zip(grads, values):
                    accumulator.add_(value.detach())
    return grads, dict(objective=total, valid_count=valid_count, approx_kl=kl,
                       replay_logprob_max_error=replay_error)


def flatten_group(entries, tensors):
    return torch.cat([(tensors[name] if index is None else tensors[name][index]).reshape(-1)
                      for name, index in entries]).detach().cpu().double().numpy()


def consistency(vectors):
    """Pairwise alignment and finite-B corrected signal power (iid batches)."""
    x = np.asarray(vectors, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1)
    pairs = []
    for i in range(len(x)):
        for j in range(i + 1, len(x)):
            denom = norms[i] * norms[j]
            pairs.append(dict(batch_i=i, batch_j=j,
                              cosine=float(np.clip(x[i] @ x[j] / denom, -1, 1)) if denom > 1e-24 else None))
    cosines = [p["cosine"] for p in pairs if p["cosine"] is not None]
    independent_cosines = np.asarray([p["cosine"] for p in pairs
                                      if p["batch_i"] % 2 == 0 and p["batch_j"] == p["batch_i"] + 1
                                      and p["cosine"] is not None])
    cosine_ci = None
    if len(independent_cosines) >= 2:
        rng = np.random.default_rng(7021)
        samples = independent_cosines[rng.integers(len(independent_cosines), size=(10000, len(independent_cosines)))].mean(1)
        cosine_ci = np.quantile(samples, [.025, .975]).tolist()
    mean = x.mean(0)
    noise_power = float(np.square(x - mean).sum() / (len(x) - 1))
    signal_power = float(mean @ mean - noise_power / len(x))
    result = dict(batches=len(x), zero_gradient_batches=int((norms <= 1e-12).sum()),
                  gradient_norm_mean=float(norms.mean()), gradient_norm_median=float(np.median(norms)),
                  mean_gradient_norm=float(np.linalg.norm(mean)),
                  cancellation_ratio=float(np.linalg.norm(mean) / norms.mean()) if norms.mean() > 1e-12 else None,
                  cosine_mean=float(np.mean(cosines)) if cosines else None,
                  cosine_median=float(np.median(cosines)) if cosines else None,
                  cosine_negative_fraction=float(np.mean(np.asarray(cosines) < 0)) if cosines else None,
                  independent_cosine_pairs=len(independent_cosines),
                  independent_cosine_mean=float(independent_cosines.mean()) if len(independent_cosines) else None,
                  independent_cosine_mean_bootstrap_95ci=cosine_ci,
                  batch_noise_power=noise_power, corrected_signal_power=signal_power,
                  signal_to_batch_noise=float(np.sqrt(max(0., signal_power) / noise_power)) if noise_power > 0 else None)
    return result, pairs


def transfer(actor, train, heldout, gradient, clip_ratio, chunk_size, relative_steps):
    """Small +/- Euclidean steps of weight head only, always restored."""
    params = tuple(actor.weight_output.parameters())
    originals = [p.detach().clone() for p in params]
    flat = torch.as_tensor(gradient, dtype=originals[0].dtype, device=originals[0].device)
    norm = float(flat.norm())
    base_norm = float(torch.cat([p.reshape(-1) for p in originals]).norm())
    if norm <= 1e-12:
        return []
    baselines = [objective(actor, data, clip_ratio, chunk_size)[1] for data in (train, heldout)]
    rows = []
    try:
        for step in relative_steps:
            for sign in (1, -1):
                displacement = flat * (sign * step * max(base_norm, 1e-12) / norm)
                offset = 0
                with torch.no_grad():
                    for p, original in zip(params, originals):
                        p.copy_(original + displacement[offset:offset + p.numel()].reshape_as(p))
                        offset += p.numel()
                results = [objective(actor, data, clip_ratio, chunk_size)[1] for data in (train, heldout)]
                rows.append(dict(relative_step=step, direction=sign,
                                 train_objective_delta=results[0]["objective"] - baselines[0]["objective"],
                                 heldout_objective_delta=results[1]["objective"] - baselines[1]["objective"],
                                 train_approx_kl=results[0]["approx_kl"], heldout_approx_kl=results[1]["approx_kl"]))
    finally:
        with torch.no_grad():
            for p, original in zip(params, originals):
                p.copy_(original)
    return rows


def diagnose(checkpoint, output, args):
    agent, env, episode = load_agent(checkpoint, args.device, args.config)
    if float(setting(env.config, "dropout", 0.)) != 0:
        raise ValueError("This frozen-policy protocol requires dropout=0 to match training sampling/replay.")
    actor = agent.policy.actor
    base_episodes = args.base_episodes or int(setting(env.config, "rollout_episodes", 1))
    if base_episodes <= 0:
        raise ValueError("base episodes must be positive.")
    # Only head derivatives are needed; shared features remain fixed but teacher-forced.
    named = {name: p for name, p in actor.named_parameters()
             if name.startswith(("weight_output.", "residual_mean_output.", "residual_log_std_output."))}
    for name, p in actor.named_parameters():
        p.requires_grad_(name in named)
    groups = {name: entries for name, entries in _actor_groups(actor).items() if name in HEADS}
    clip_ratio = agent.policy.clip_ratio
    scales = sorted(set(args.scales))
    max_episodes = base_episodes * max(scales)
    n = args.batches * max_episodes
    # Every episode has a unique scene seed; different action RNG stream as well.
    rng = np.random.default_rng(args.seed)
    scene_seeds = rng.choice(2_000_000_000, size=n, replace=False)
    action_seeds = rng.choice(2_000_000_000, size=n, replace=False)
    protocol = dict(checkpoint=str(checkpoint), checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    episode=episode, batches=args.batches, base_episodes=base_episodes,
                    scales=scales, total_collected_episodes=n, seed=args.seed, device=args.device,
                    relative_steps=args.relative_steps, torch_version=torch.__version__,
                    normalization="per batch, all samples, population std; as training",
                    gradient="PPO surrogate ascent, before clipping, no auxiliary losses",
                    scale_reuse="nested episode prefixes within batch; independent across batches",
                    rollout="stochastic native policy, native safety filter, original decision order",
                    transfer="weight head only; Euclidean relative steps, not Adam or actual return",
                    config=env.config)
    write_json(output / "manifest.json", protocol)
    print(f"{checkpoint.parent.parent.name}/{checkpoint.name}: {n} episodes; {args.batches} batches; base={base_episodes}", flush=True)
    vectors = {scale: {head: [] for head in groups} for scale in scales}
    batch_rows, episode_rows, transfer_rows, pair_rows, summary_rows = [], [], [], [], []
    previous = None
    for batch_id in range(args.batches):
        first = batch_id * max_episodes
        seeds = [(int(scene_seeds[k]), int(action_seeds[k])) for k in range(first, first + max_episodes)]
        data, ends, episodes = collect(agent, env, seeds)
        episode_rows.extend(dict(batch=batch_id, episode_in_batch=k, **row) for k, row in enumerate(episodes))
        current = {}
        for scale in scales:
            batch = prepare_batch(data, ends[base_episodes * scale - 1])
            gradients, stats = objective(actor, batch, clip_ratio, args.chunk_size, tuple(named.values()))
            if stats["replay_logprob_max_error"] > 1e-3:
                raise RuntimeError(f"Sampling/replay logprob mismatch: {stats['replay_logprob_max_error']}; aborting misleading diagnostics.")
            mapping = dict(zip(named, gradients))
            for head, entries in groups.items():
                vector = flatten_group(entries, mapping)
                vectors[scale][head].append(vector)
                batch_rows.append(dict(scale=scale, batch=batch_id, head=head, episodes=base_episodes * scale,
                                       transitions=len(batch["actions"]), gradient_norm=float(np.linalg.norm(vector)),
                                       raw_advantage_mean=float(batch["advantages"].mean()),
                                       raw_advantage_std=float(batch["advantages"].std(unbiased=False)), **stats))
            current[scale] = batch
            # Disjoint pairs: 0<->1, 2<->3, ... . Both directions are reported.
            if previous is not None:
                for train_id, test_id, train, test in (
                    (batch_id - 1, batch_id, previous[scale], batch),
                    (batch_id, batch_id - 1, batch, previous[scale])):
                    for row in transfer(actor, train, test, vectors[scale]["weight_head"][train_id],
                                        clip_ratio, args.chunk_size, args.relative_steps):
                        transfer_rows.append(dict(scale=scale, train_batch=train_id, heldout_batch=test_id, **row))
        previous = current if batch_id % 2 == 0 else None
        write_csv(output / "episodes.csv", episode_rows)
        write_csv(output / "batch_gradients.csv", batch_rows)
        write_csv(output / "transfer.csv", transfer_rows)
        np.savez_compressed(output / "gradient_vectors.npz",
                            **{f"scale_{scale}__{head}": np.asarray(v) for scale, heads in vectors.items() for head, v in heads.items()})
        print(f"  batch {batch_id + 1}/{args.batches}: collected {len(data['actions'])} transitions", flush=True)
    for scale in scales:
        for head, values in vectors[scale].items():
            stats, pairs = consistency(values)
            summary_rows.append(dict(scale=scale, episodes_per_batch=base_episodes * scale, head=head, **stats))
            pair_rows.extend(dict(scale=scale, head=head, **row) for row in pairs)
    transfer_summary = []
    for scale in scales:
        for step in args.relative_steps:
            rows = [r for r in transfer_rows if r["scale"] == scale and r["relative_step"] == step and r["direction"] == 1]
            if rows:
                transfer_summary.append(dict(scale=scale, relative_step=step, directed_transfers=len(rows),
                    train_improved_fraction=float(np.mean([r["train_objective_delta"] > 0 for r in rows])),
                    heldout_improved_fraction=float(np.mean([r["heldout_objective_delta"] > 0 for r in rows])),
                    mean_heldout_objective_delta=float(np.mean([r["heldout_objective_delta"] for r in rows])),
                    max_heldout_approx_kl=max(r["heldout_approx_kl"] for r in rows)))
    write_csv(output / "pairwise_cosines.csv", pair_rows)
    write_csv(output / "consistency.csv", summary_rows)
    write_json(output / "summary.json", dict(consistency=summary_rows, transfer=transfer_summary,
        limitations=["Pairwise cosines share batches: pairs are not independent replicates.",
                     "Nonpositive corrected signal power means unresolved signal, not proof of zero gradient.",
                     "Across-scale data are nested, not independent experiments.",
                     "Surrogate transfer does not establish improvement in environment return.",
                     "Batch gradients describe the frozen starting point, not later PPO epochs or Adam updates."]))
    for row in summary_rows:
        if row["head"] == "weight_head":
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, action="append", help="Repeat for multiple checkpoints.")
    parser.add_argument("--config", type=Path, help="Fallback only for legacy checkpoints without embedded config.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/测试/ppo_gradient_consistency" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batches", type=int, default=20, help="Independent batches per scale, even number >=4.")
    parser.add_argument("--base-episodes", type=int, help="Default: checkpoint training rollout_episodes.")
    parser.add_argument("--scales", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--relative-steps", type=float, nargs="+", default=[1e-4, 3e-4, 1e-3])
    parser.add_argument("--chunk-size", type=int, default=128, help="Memory chunk, not statistical batch size.")
    parser.add_argument("--threads", type=int, default=1, help="Torch CPU threads; small networks often run faster with one.")
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args()
    if args.batches < 4 or args.batches % 2 or min(args.scales) < 1 or args.chunk_size < 1 or args.threads < 1:
        parser.error("Require even --batches >=4, positive scales/chunk-size/threads.")
    if args.base_episodes is not None and args.base_episodes < 1:
        parser.error("--base-episodes must be positive.")
    if any(not np.isfinite(s) or s <= 0 for s in args.relative_steps):
        parser.error("--relative-steps must be finite and positive.")
    torch.set_num_threads(args.threads)
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory is nonempty; use a new directory to preserve previous results.")
    checkpoints = [p.resolve(strict=True) for p in args.checkpoint]
    output.mkdir(parents=True, exist_ok=True)
    for index, checkpoint in enumerate(checkpoints):
        destination = output / f"{index:02d}_{checkpoint.parent.parent.name}_{checkpoint.stem}"
        destination.mkdir()
        diagnose(checkpoint, destination, args)
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()
