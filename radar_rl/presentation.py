"""Visualisation helpers for rollout and training results."""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from .geometry import lla_to_enu


def plot_trajectories(
    trajectory: list[dict[str, Any]],
    reference_lla: np.ndarray,
    *,
    output_path: str | Path | None = None,
):
    """Plot 2-D EN trajectories for all radars and the static target."""
    if not trajectory:
        raise ValueError("trajectory must contain at least one transition.")
    reference = np.asarray(reference_lla, dtype=float)
    if reference.shape != (3,):
        raise ValueError("reference_lla must have shape (3,).")

    detector_positions = [trajectory[0]["detector_positions_before"]]
    detector_positions.extend(item["detector_positions_after"] for item in trajectory)
    target_positions = [trajectory[0]["target_positions_before"]]
    target_positions.extend(item["target_positions_after"] for item in trajectory)
    detector_enu = np.asarray([lla_to_enu(positions, reference) for positions in detector_positions])
    target_enu = np.asarray([lla_to_enu(positions[0], reference) for positions in target_positions])

    figure, axis = plt.subplots(figsize=(8, 7))
    for detector_id in range(detector_enu.shape[1]):
        axis.plot(
            detector_enu[:, detector_id, 0],
            detector_enu[:, detector_id, 1],
            marker="o",
            label=f"Radar {detector_id}",
        )
    axis.plot(target_enu[:, 0], target_enu[:, 1], "r*", markersize=12, label="Target")
    axis.set_xlabel("East (m)")
    axis.set_ylabel("North (m)")
    axis.set_title("Random-agent radar rollout")
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, alpha=0.3)
    axis.legend()

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=150, bbox_inches="tight")
        plt.close(figure)
        return output
    return figure


def plot_training_curve(*args, **kwargs):
    # TODO
    pass
