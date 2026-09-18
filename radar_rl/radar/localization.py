"""Fixed-altitude 2-D TDOA localisation and CRLB precision model."""

import numpy as np

from ..dataclasss import LocalizationConfig


def compute_tdoa(
    receiver_positions: np.ndarray,
    target_position: np.ndarray,
    *,
    reference_index: int = 0,
    speed_of_light_m_s: float = 299_792_458.0,
) -> np.ndarray:
    """Return N-1 TDOA values ``(range_j - range_ref) / c`` in seconds."""
    receivers, target = _validated_geometry(receiver_positions, target_position)
    _validate_reference(reference_index, len(receivers))
    if not np.isfinite(speed_of_light_m_s) or speed_of_light_m_s <= 0.0:
        raise ValueError("speed_of_light_m_s must be a positive finite number.")
    ranges = np.linalg.norm(receivers - target, axis=1)
    indices = _non_reference_indices(len(receivers), reference_index)
    return (ranges[indices] - ranges[reference_index]) / speed_of_light_m_s


def compute_tdoa_covariance(
    snr_per_receiver: np.ndarray,
    config: LocalizationConfig,
    *,
    reference_index: int = 0,
) -> np.ndarray:
    """Return TDOA covariance in seconds squared.

    Each receiver timing error follows the ideal AWGN delay-estimation CRLB,
    scaled for implementation and channel loss:
    ``timing_std_scale / (2*sqrt(2)*pi*B_rms*sqrt(SNR))``.  A TDOA
    measurement contains the independent errors of its receiver and the
    reference receiver.
    """
    snr = np.asarray(snr_per_receiver, dtype=float)
    if snr.ndim != 1 or len(snr) < 3 or not np.all(np.isfinite(snr)) or np.any(snr <= 0.0):
        raise ValueError("snr_per_receiver must contain at least three positive finite values.")
    _validate_localization_config(config)
    _validate_reference(reference_index, len(snr))

    timing_variance = (
        config.timing_std_scale
        / (2.0 * np.sqrt(2.0) * np.pi * config.signal_bandwidth_hz * np.sqrt(snr))
    ) ** 2
    indices = _non_reference_indices(len(snr), reference_index)
    covariance = np.full((len(indices), len(indices)), timing_variance[reference_index], dtype=float)
    covariance[np.diag_indices_from(covariance)] += timing_variance[indices]
    return covariance


def compute_fim(
    receiver_positions: np.ndarray,
    target_position: np.ndarray,
    snr_per_receiver: np.ndarray,
    config: LocalizationConfig,
    *,
    reference_index: int = 0,
) -> np.ndarray:
    """Return the 2x2 TDOA Fisher information matrix for target EN position."""
    receivers, target = _validated_geometry(receiver_positions, target_position)
    if len(receivers) < 3:
        raise ValueError("2-D TDOA localisation requires at least three receivers.")
    _validate_localization_config(config)
    _validate_reference(reference_index, len(receivers))
    snr = np.asarray(snr_per_receiver, dtype=float)
    if snr.shape != (len(receivers),):
        raise ValueError("snr_per_receiver must contain one value per receiver.")

    ranges = np.linalg.norm(receivers - target, axis=1)
    if np.any(ranges <= 1e-9):
        raise ValueError("a receiver cannot occupy the target position.")
    range_gradients_xy = (target[:2] - receivers[:, :2]) / ranges[:, None]
    indices = _non_reference_indices(len(receivers), reference_index)
    jacobian = range_gradients_xy[indices] - range_gradients_xy[reference_index]
    range_difference_covariance = (
        config.speed_of_light_m_s ** 2
        * compute_tdoa_covariance(snr, config, reference_index=reference_index)
    )
    try:
        inverse_covariance = np.linalg.inv(range_difference_covariance)
    except np.linalg.LinAlgError:
        return np.zeros((2, 2), dtype=float)
    return jacobian.T @ inverse_covariance @ jacobian


def compute_localization_rmse(
    receiver_positions: np.ndarray,
    target_position: np.ndarray,
    snr_per_receiver: np.ndarray,
    config: LocalizationConfig,
    *,
    reference_index: int = 0,
) -> float:
    """Return the 2-D CRLB RMSE in metres, or infinity for singular geometry."""
    fim = compute_fim(
        receiver_positions, target_position, snr_per_receiver, config, reference_index=reference_index
    )
    if np.linalg.matrix_rank(fim) < 2:
        return float("inf")
    try:
        covariance = np.linalg.inv(fim)
    except np.linalg.LinAlgError:
        return float("inf")
    rmse_squared = float(np.trace(covariance))
    return float(np.sqrt(rmse_squared)) if np.isfinite(rmse_squared) and rmse_squared >= 0.0 else float("inf")


def _validated_geometry(receiver_positions: np.ndarray, target_position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    receivers = np.asarray(receiver_positions, dtype=float)
    target = np.asarray(target_position, dtype=float)
    if receivers.ndim != 2 or receivers.shape[1] not in (2, 3) or len(receivers) == 0:
        raise ValueError("receiver_positions must have shape (N, 2) or (N, 3).")
    if target.shape != (receivers.shape[1],):
        raise ValueError("target_position must have the same coordinate dimension as receiver_positions.")
    if not np.all(np.isfinite(receivers)) or not np.all(np.isfinite(target)):
        raise ValueError("positions must contain only finite values.")
    if receivers.shape[1] == 2:
        receivers = np.column_stack((receivers, np.zeros(len(receivers))))
        target = np.append(target, 0.0)
    return receivers, target


def _validate_localization_config(config: LocalizationConfig) -> None:
    if not isinstance(config, LocalizationConfig):
        raise TypeError("config must be a LocalizationConfig.")
    for name in ("signal_bandwidth_hz", "timing_std_scale", "speed_of_light_m_s"):
        value = float(getattr(config, name))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"config.{name} must be a positive finite number.")


def _validate_reference(reference_index: int, receiver_count: int) -> None:
    if not 0 <= reference_index < receiver_count:
        raise ValueError("reference_index must identify a receiver.")


def _non_reference_indices(receiver_count: int, reference_index: int) -> np.ndarray:
    return np.array([index for index in range(receiver_count) if index != reference_index])
