"""False-target consistency probability for range-delay spoofing.

The implementation follows ``delta_comp.m`` and ``Pf_theoretics.m``: every
radar observes a false target on the true target bearing with range increased
by a common delay.  A pair passes the consistency gate when its position
difference falls inside a Mahalanobis chi-square gate.
"""

from math import exp
from itertools import combinations

import numpy as np

from ..dataclasss import SpoofingConfig


def compute_false_target_positions(
    radar_positions: np.ndarray, target_position: np.ndarray, delay_distance_m: float
) -> np.ndarray:
    """Return the 2-D false target estimated by each radar.

    The false target remains on the true-target bearing and its range is
    increased by ``delay_distance_m``.
    """
    radars, target = _validated_geometry(radar_positions, target_position)
    if not np.isfinite(delay_distance_m):
        raise ValueError("delay_distance_m must be finite.")
    offsets = target - radars
    ranges = np.linalg.norm(offsets, axis=1)
    if np.any(ranges <= 1e-9):
        raise ValueError("a radar cannot occupy the target position.")
    false_ranges = ranges + float(delay_distance_m)
    if np.any(false_ranges <= 0.0):
        raise ValueError("delay_distance_m produces a non-positive false-target range.")
    return radars + offsets * (false_ranges / ranges)[:, None]


def compute_false_target_covariances(
    radar_positions: np.ndarray,
    target_position: np.ndarray,
    range_error_m: float | np.ndarray,
    angle_error_rad: float | np.ndarray,
    delay_distance_m: float,
) -> np.ndarray:
    """Return one 2x2 Cartesian false-target covariance per radar."""
    radars, target = _validated_geometry(radar_positions, target_position)
    count = len(radars)
    range_error = _per_radar_values(range_error_m, count, "range_error_m", positive=True)
    angle_error = _per_radar_values(angle_error_rad, count, "angle_error_rad", positive=True)
    false_targets = compute_false_target_positions(radars, target, delay_distance_m)
    vectors = false_targets - radars
    false_ranges = np.linalg.norm(vectors, axis=1)
    bearings = np.arctan2(vectors[:, 1], vectors[:, 0])
    transforms = np.empty((count, 2, 2), dtype=float)
    transforms[:, 0, 0] = np.cos(bearings)
    transforms[:, 0, 1] = -false_ranges * np.sin(bearings)
    transforms[:, 1, 0] = np.sin(bearings)
    transforms[:, 1, 1] = false_ranges * np.cos(bearings)
    polar_covariances = np.zeros((count, 2, 2), dtype=float)
    polar_covariances[:, 0, 0] = range_error**2
    polar_covariances[:, 1, 1] = angle_error**2
    return transforms @ polar_covariances @ np.swapaxes(transforms, 1, 2)


def compute_pair_spoofing_probability(delta: np.ndarray, covariance: np.ndarray, threshold: float) -> float:
    """Return ``P((X)^T R^-1 X <= threshold)`` for ``X ~ N(delta, R)``."""
    difference = np.asarray(delta, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if difference.shape != (2,) or not np.all(np.isfinite(difference)):
        raise ValueError("delta must be a finite vector with shape (2,).")
    if covariance.shape != (2, 2) or not np.all(np.isfinite(covariance)):
        raise ValueError("covariance must be a finite matrix with shape (2, 2).")
    if not np.isfinite(threshold) or threshold < 0.0:
        raise ValueError("threshold must be a non-negative finite number.")
    covariance = 0.5 * (covariance + covariance.T)
    try:
        inverse_covariance = np.linalg.inv(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError("covariance must be positive definite.") from error
    noncentrality = float(difference @ inverse_covariance @ difference)
    if noncentrality < -1e-10:
        raise ValueError("covariance must be positive definite.")
    return _noncentral_chi_square_cdf_2dof(float(threshold), max(0.0, noncentrality))


def compute_spoofing_probability(
    radar_positions: np.ndarray, target_position: np.ndarray, config: SpoofingConfig
) -> float:
    """Return the approximate probability that a delayed false target passes all pair gates.

    Pair events share radar measurements, so they are not strictly independent.
    As a practical first version, their joint probability is approximated by
    the product of the pairwise consistency probabilities.
    """
    if not isinstance(config, SpoofingConfig):
        raise TypeError("config must be a SpoofingConfig.")
    if config.chi_square_dof != 2:
        raise ValueError("only chi_square_dof=2 is supported by the 2-D model.")
    if not 0.0 < config.chi_square_alpha < 1.0:
        raise ValueError("chi_square_alpha must be in (0, 1).")
    radars, target = _validated_geometry(radar_positions, target_position)
    if len(radars) < 2:
        raise ValueError("spoofing consistency requires at least two radars.")
    false_targets = compute_false_target_positions(radars, target, config.false_target_delay_distance_m)
    covariances = compute_false_target_covariances(
        radars, target, config.range_error_m, config.angle_error_rad, config.false_target_delay_distance_m
    )
    threshold = -2.0 * np.log(config.chi_square_alpha)
    probabilities = [
        compute_pair_spoofing_probability(false_targets[first] - false_targets[second], covariances[first] + covariances[second], threshold)
        for first, second in combinations(range(len(radars)), 2)
    ]
    return float(np.prod(probabilities))


def _noncentral_chi_square_cdf_2dof(threshold: float, noncentrality: float) -> float:
    """CDF of chi-square(2, noncentrality), using its Poisson mixture."""
    x = threshold / 2.0
    poisson_mean = noncentrality / 2.0
    weight = exp(-poisson_mean)
    total = 0.0
    central_density_term = exp(-x)
    central_cdf = 1.0 - central_density_term
    for index in range(512):
        total += weight * central_cdf
        if index > poisson_mean and weight < 1e-14:
            break
        weight *= poisson_mean / (index + 1.0)
        central_density_term *= x / (index + 1.0)
        central_cdf -= central_density_term
        central_cdf = max(0.0, central_cdf)
    return float(np.clip(total, 0.0, 1.0))


def _validated_geometry(radar_positions: np.ndarray, target_position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    radars = np.asarray(radar_positions, dtype=float)
    target = np.asarray(target_position, dtype=float)
    if radars.ndim != 2 or radars.shape[1] not in (2, 3) or len(radars) == 0:
        raise ValueError("radar_positions must have shape (N, 2) or (N, 3).")
    if target.shape != (radars.shape[1],) or not np.all(np.isfinite(radars)) or not np.all(np.isfinite(target)):
        raise ValueError("target_position must match radar coordinate dimension and all positions must be finite.")
    return radars[:, :2], target[:2]


def _per_radar_values(values: float | np.ndarray, count: int, name: str, *, positive: bool) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim == 0:
        result = np.full(count, result.item(), dtype=float)
    if result.shape != (count,) or not np.all(np.isfinite(result)) or (positive and np.any(result <= 0.0)):
        qualifier = "positive finite" if positive else "finite"
        raise ValueError(f"{name} must be a {qualifier} scalar or contain one value per radar.")
    return result
