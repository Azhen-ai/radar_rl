"""Evaluate equal-weight and random physics-guided baselines on frozen scenes.

The baselines deliberately share JointPPO's action interpretation: three
simplex weights, a bounded two-dimensional residual, and a movement fraction.
They are not trainable policies and are never used for checkpoint selection.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar_rl.dataclasss import RadarAction
from radar_rl.environment import RadarEnvironment
from radar_rl.geometry import enu_to_lla, lla_to_enu
from radar_rl.safety import ThreatZoneSafetyFilter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate random and equal-weight rule baselines on frozen scenes.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(31001, 31031)))
    parser.add_argument("--random-seed", type=int, default=20261105, help="Seed for the Random baseline actions.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "random_equal_test_id")
    return parser.parse_args()


def load_config(path: Path, seen: set[Path] | None = None) -> dict:
    path = path.resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError(f"cyclic config inheritance involving {path}")
    seen.add(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    parent = config.pop("extends", None)
    if parent is None:
        return config
    if not isinstance(parent, str) or not parent:
        raise ValueError("extends must be a non-empty relative YAML path")
    return merge_mapping(load_config(path.parent / parent, seen), config)


def merge_mapping(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        result[key] = merge_mapping(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else copy.deepcopy(value)
    return result


def ppo_setting(config: dict, name: str, default):
    return config.get("training", {}).get("joint_ppo", {}).get(name, default)


def actions_from_components(config: dict, state, weights: np.ndarray, residual_logits: np.ndarray, movement_fraction: np.ndarray, safety_filter):
    """Apply precisely the execution geometry used by ``JointPPOAgent``."""
    residual_scale = float(ppo_setting(config, "residual_scale", 0.1))
    direction = np.sum(weights[:, :, None] * state.physical_directions, axis=1) + residual_scale * residual_logits
    direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(min=1e-12)
    current_enu = lla_to_enu(state.detector_positions, state.reference_lla)
    destinations_enu = current_enu.copy()
    destinations_enu[:, :2] += direction * (state.action_distances_m * movement_fraction)[:, None]
    if safety_filter is not None:
        filtered = safety_filter.filter(current_enu, destinations_enu, state.target_position_enu, state.threat_radius_m)
        destinations_enu = filtered.destinations_enu
        intervened = bool(np.any(filtered.interventions))
    else:
        intervened = False
    destinations_lla = enu_to_lla(destinations_enu, state.reference_lla)
    return [RadarAction(destination=item, reference_lla=state.reference_lla, local_destination=local) for item, local in zip(destinations_lla, destinations_enu)], intervened


def evaluate(name: str, config: dict, seeds: list[int], random_seed: int) -> dict:
    env = RadarEnvironment(config)
    safety = ppo_setting(config, "safety", {})
    safety_filter = ThreatZoneSafetyFilter(margin_m=float(safety.get("filter_margin_m", 1.0))) if safety.get("enabled", False) else None
    rows = []
    for scene_seed in seeds:
        # Per-scene generator prevents the result for one scene from depending
        # on how many steps a preceding scene happened to last.
        rng = np.random.default_rng(np.random.SeedSequence([random_seed, scene_seed]))
        state = env.reset(seed=scene_seed, joint=True)
        rewards: list[float] = []; pds: list[float] = []; rmses: list[float] = []; spoofs: list[float] = []
        interventions = 0; violations: dict[str, int] = {}
        while True:
            count = len(state.detector_positions)
            if name == "equal":
                weights = np.full((count, 3), 1.0 / 3.0); residual = np.zeros((count, 2)); fraction = np.ones(count)
            else:
                weights = rng.dirichlet(np.ones(3), size=count); residual = rng.uniform(-1.0, 1.0, size=(count, 2)); fraction = rng.uniform(0.0, 1.0, size=count)
            actions, intervened = actions_from_components(config, state, weights, residual, fraction, safety_filter)
            state, reward, terminated, truncated, info = env.step(actions, joint=True)
            rewards.append(float(reward)); interventions += int(intervened)
            metrics = info["metrics"]
            pds.append(float(metrics["detection_probability"])); rmses.append(float(metrics["localization_rmse"])); spoofs.append(float(metrics["spoofing_probability"]))
            for constraint in info["violated_constraints"]:
                violations[constraint] = violations.get(constraint, 0) + 1
            if terminated or truncated:
                break
        rows.append({"seed": scene_seed, "reward": float(sum(rewards)), "steps": len(rewards), "mean_detection_probability": float(np.mean(pds)), "mean_localization_rmse": float(np.mean(rmses)), "mean_spoofing_probability": float(np.mean(spoofs)), "intervention_rate": interventions / len(rewards), "terminated": bool(terminated), "constraint_violations": violations})
    def summary(field: str) -> dict[str, float]:
        values = np.asarray([row[field] for row in rows], dtype=float)
        return {"mean": float(values.mean()), "std": float(values.std(ddof=0))}
    return {"policy": name, "episodes": rows, "aggregate": {key: summary(key) for key in ("reward", "steps", "mean_detection_probability", "mean_localization_rmse", "mean_spoofing_probability", "intervention_rate")} | {"termination_rate": float(np.mean([row["terminated"] for row in rows]))}}


def main() -> None:
    args = parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must be non-empty and unique")
    config = load_config(args.config)
    report = {"config": str(args.config), "seeds": args.seeds, "random_seed": args.random_seed, "policies": [evaluate(name, config, args.seeds, args.random_seed) for name in ("equal", "random")]}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "results.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for policy in report["policies"]:
        metrics = policy["aggregate"]
        print(f"{policy['policy']}: reward={metrics['reward']['mean']:.3f} +/- {metrics['reward']['std']:.3f}; termination={metrics['termination_rate']:.3f}")
    print(f"results={output}")


if __name__ == "__main__":
    main()
