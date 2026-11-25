"""Create a BC actor checkpoint with constant initial latent Gaussian stds."""
import argparse
import math
from pathlib import Path

import torch

from train_jointppo import setting


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--heading-std", type=float, default=0.15)
    p.add_argument("--movement-std", type=float, default=0.15)
    a = p.parse_args()
    if a.actor.resolve() == a.output.resolve():
        raise ValueError("Output must differ from the source checkpoint")
    saved = torch.load(a.actor, map_location="cpu")
    config = saved["config"]
    if setting(config, "action_parameterization", "") != "direct_heading":
        raise ValueError("Expected direct_heading actor")
    low = float(setting(config, "min_residual_std", 0.05))
    high = float(setting(config, "max_residual_std", 1.0))
    values = (a.heading_std, a.movement_std)
    if any(not math.isfinite(x) or not low < x < high for x in values):
        raise ValueError(f"Standard deviations must be strictly between {low} and {high}")
    bias = [math.log((x - low) / (high - x)) for x in values]
    state = saved["actor"]
    if state["residual_log_std_output.weight"].shape[0] != 2:
        raise ValueError("Expected two standard-deviation outputs")
    state["residual_log_std_output.weight"] = torch.zeros_like(state["residual_log_std_output.weight"])
    state["residual_log_std_output.bias"] = torch.tensor(bias, dtype=state["residual_log_std_output.bias"].dtype)
    saved["exploration_initialization"] = {"source": str(a.actor), "heading_latent_std": values[0], "movement_latent_std": values[1]}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, a.output)
    print(f"Saved {a.output}: heading std={values[0]}, movement std={values[1]}")


if __name__ == "__main__":
    main()
