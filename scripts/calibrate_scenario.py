"""Sample a scenario configuration and report the physical metric ranges."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from radar_rl.environment import RadarEnvironment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Calibrate physical metric ranges before training.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default.yaml")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def summary(values: list[float]) -> dict[str, float]:
    data = np.asarray(values, dtype=float)
    return {
        "min": float(np.min(data)), "p05": float(np.quantile(data, 0.05)),
        "p50": float(np.quantile(data, 0.50)), "p95": float(np.quantile(data, 0.95)),
        "max": float(np.max(data)), "mean": float(np.mean(data)),
    }


def main() -> None:
    args = parse_args()
    if args.samples <= 0:
        raise ValueError("samples must be positive.")
    with args.config.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping.")

    env = RadarEnvironment(config)
    joint_pd, rmse, spoofing, snr = [], [], [], []
    for index in range(args.samples):
        env.reset(seed=args.seed + index)
        metrics = env.evaluate_configuration()
        joint_pd.append(metrics["detection_probability"])
        rmse.append(metrics["localization_rmse"])
        spoofing.append(metrics["spoofing_probability"])
        snr.extend(np.asarray(metrics["snr_per_detector"], dtype=float).tolist())

    report = {
        "samples": args.samples,
        "joint_detection_probability": summary(joint_pd),
        "localization_rmse_m": summary(rmse),
        "spoofing_probability": summary(spoofing),
        "per_detector_linear_snr": summary(snr),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
