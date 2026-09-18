"""Finite-difference performance-improvement directions for radar placement."""

from collections.abc import Callable

import numpy as np

from ..dataclasss import DetectionConfig, LocalizationConfig, SpoofingConfig
from .detection import compute_combined_detection_probability, compute_detection_probability, compute_snr
from .localization import compute_localization_rmse
from .spoofing import compute_spoofing_probability


def compute_detection_directions(radar_positions: np.ndarray, target_position: np.ndarray, config: DetectionConfig, *, step_m: float = 1.0) -> np.ndarray:
    """Return normalized ``grad(Pd_joint)`` for each radar position."""
    return _finite_difference_directions(radar_positions, lambda p: _joint_detection_probability(p, target_position, config), step_m, 1.0)


def compute_localization_directions(
    radar_positions: np.ndarray,
    target_position: np.ndarray,
    detection_config: DetectionConfig,
    localization_config: LocalizationConfig,
    *,
    step_m: float = 1.0,
) -> np.ndarray:
    """Return normalized ``-grad(TDOA_CRLB_RMSE)`` directions.

    Every finite-difference perturbation recomputes received SNR, so this
    direction includes both TDOA geometry and position-dependent timing
    precision rather than treating SNR as a fixed external input.
    """
    return _finite_difference_directions(
        radar_positions,
        lambda p: compute_localization_rmse(p, target_position, compute_snr(p, target_position, detection_config), localization_config),
        step_m,
        -1.0,
    )


def compute_spoofing_directions(radar_positions: np.ndarray, target_position: np.ndarray, config: SpoofingConfig, *, step_m: float = 1.0) -> np.ndarray:
    """Return normalized ``-grad(P_spoof)`` directions."""
    return _finite_difference_directions(radar_positions, lambda p: compute_spoofing_probability(p, target_position, config), step_m, -1.0)


def _joint_detection_probability(positions: np.ndarray, target: np.ndarray, config: DetectionConfig) -> float:
    snr = compute_snr(positions, target, config)
    return compute_combined_detection_probability(compute_detection_probability(snr, config.false_alarm_probability))


def _finite_difference_directions(positions: np.ndarray, objective: Callable[[np.ndarray], float], step_m: float, sign: float) -> np.ndarray:
    points = np.asarray(positions, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or not np.all(np.isfinite(points)):
        raise ValueError("radar_positions must be finite with shape (N, 2) or (N, 3).")
    if not np.isfinite(step_m) or step_m <= 0.0:
        raise ValueError("step_m must be a positive finite number.")
    # The first-stage physical model is fixed-altitude 2-D.  For an (N, 3)
    # input the third coordinate remains fixed and its direction is zero.
    active_coordinates = 2
    gradient = np.zeros_like(points)
    for radar_index in range(len(points)):
        for coordinate in range(active_coordinates):
            plus, minus = points.copy(), points.copy()
            plus[radar_index, coordinate] += step_m
            minus[radar_index, coordinate] -= step_m
            plus_value, minus_value = objective(plus), objective(minus)
            if np.isfinite(plus_value) and np.isfinite(minus_value):
                gradient[radar_index, coordinate] = sign * (plus_value - minus_value) / (2.0 * step_m)
    norms = np.linalg.norm(gradient, axis=1, keepdims=True)
    return gradient / (norms + 1e-12)
