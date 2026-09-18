"""Hard constraints for collaborative detector deployment.

All positions accepted by this module are local Cartesian/ENU coordinates in
metres, with shape ``(3,)`` or ``(N, 3)``. Convert external LLA coordinates
with :mod:`radar_rl.geometry` before applying these Euclidean constraints.
"""

import numpy as np

from ..dataclasss import ConstraintEvaluation, ConstraintEvaluationInput


_GEOMETRY_TOLERANCE_M = 1e-6


def check_reachability(
    initial_positions: np.ndarray,
    planned_positions: np.ndarray,
    max_speeds: float | np.ndarray,
    time_horizon: float,
) -> bool:
    """Check ``||pos_j^T - pos_j|| <= T * v_j^max`` for every detector."""
    initial = _as_positions(initial_positions, "initial_positions")
    planned = _as_positions(planned_positions, "planned_positions")
    if initial.shape != planned.shape:
        raise ValueError("initial_positions and planned_positions must have the same shape.")
    if not np.isfinite(time_horizon) or time_horizon < 0.0:
        raise ValueError("time_horizon must be a non-negative finite number.")

    speeds = _as_per_detector_values(max_speeds, len(initial), "max_speeds")
    if np.any(speeds < 0.0):
        raise ValueError("max_speeds must be non-negative.")
    displacement = np.linalg.norm(planned - initial, axis=1)
    return bool(np.all(displacement <= speeds * time_horizon + _GEOMETRY_TOLERANCE_M))


def check_threat_zone(
    detector_positions: np.ndarray,
    target_position: np.ndarray,
    threat_radius: float,
) -> bool:
    """Check that every detector is at least ``threat_radius`` from the target."""
    detectors = _as_positions(detector_positions, "detector_positions")
    target = _as_single_position(target_position, "target_position")
    if not np.isfinite(threat_radius) or threat_radius < 0.0:
        raise ValueError("threat_radius must be a non-negative finite number.")
    return bool(
        np.all(np.linalg.norm(detectors - target, axis=1) >= threat_radius - _GEOMETRY_TOLERANCE_M)
    )


def check_minimum_spacing(detector_positions: np.ndarray, min_spacing: float) -> bool:
    """Check ``||pos_i^T - pos_j^T|| >= L`` for every pair ``i < j``."""
    detectors = _as_positions(detector_positions, "detector_positions")
    if not np.isfinite(min_spacing) or min_spacing < 0.0:
        raise ValueError("min_spacing must be a non-negative finite number.")
    if len(detectors) < 2:
        return True

    pairwise_distances = np.linalg.norm(detectors[:, None, :] - detectors[None, :, :], axis=2)
    upper_triangle = pairwise_distances[np.triu_indices(len(detectors), k=1)]
    return bool(np.all(upper_triangle >= min_spacing - _GEOMETRY_TOLERANCE_M))


def evaluate_constraints(evaluation_input: ConstraintEvaluationInput) -> ConstraintEvaluation:
    """Evaluate the three Word-document deployment constraints.

    Call :meth:`ConstraintEvaluation.as_dict` when placing the result in
    ``metrics['constraints']`` for :meth:`RadarEnvironment.compute_reward`.
    """
    return ConstraintEvaluation(
        reachable=check_reachability(
            evaluation_input.initial_detector_positions,
            evaluation_input.planned_detector_positions,
            evaluation_input.max_speeds,
            evaluation_input.time_horizon,
        ),
        outside_threat_zone=check_threat_zone(
            evaluation_input.planned_detector_positions,
            evaluation_input.target_position,
            evaluation_input.threat_radius,
        ),
        minimum_spacing=check_minimum_spacing(
            evaluation_input.planned_detector_positions,
            evaluation_input.min_detector_spacing,
        ),
    )


def _as_positions(values: object, name: str) -> np.ndarray:
    positions = np.asarray(values, dtype=float)
    if positions.shape == (3,):
        positions = positions[None, :]
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (N, 3).")
    if not np.all(np.isfinite(positions)):
        raise ValueError(f"{name} must contain only finite values.")
    return positions


def _as_single_position(values: object, name: str) -> np.ndarray:
    position = np.asarray(values, dtype=float)
    if position.shape != (3,):
        raise ValueError(f"{name} must have shape (3,).")
    if not np.all(np.isfinite(position)):
        raise ValueError(f"{name} must contain only finite values.")
    return position


def _as_per_detector_values(values: object, count: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim == 0:
        result = np.full(count, result.item(), dtype=float)
    if result.shape != (count,):
        raise ValueError(f"{name} must be a scalar or have shape ({count},).")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values.")
    return result
