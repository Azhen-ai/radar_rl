"""Passive-radar SNR and cooperative detection-probability models."""

from math import erfc
from statistics import NormalDist

import numpy as np

from ..dataclasss import DetectionConfig

_BOLTZMANN_CONSTANT = 1.380649e-23
_SPEED_OF_LIGHT_M_S = 299_792_458.0
_STANDARD_NORMAL = NormalDist()


def compute_snr(
    detector_positions: np.ndarray,
    target_position: np.ndarray,
    config: DetectionConfig,
) -> np.ndarray:
    """Return each detector's linear SNR using a free-space link budget.

    Positions are local Cartesian/ENU metres.  The model implements
    ``Pt*Gt*Gr*(lambda/(4*pi*R))**2 / (k*T*B*F*L)`` and never permits a zero
    range, which would otherwise produce an infinite SNR.
    """
    detectors = _as_positions(detector_positions, "detector_positions")
    target = _as_position(target_position, "target_position")
    _validate_detection_config(config)

    receive_gain_dbi = _per_detector_values(config.receive_gain_dbi, len(detectors), "receive_gain_dbi")
    ranges = np.linalg.norm(detectors - target, axis=1)
    ranges = np.maximum(ranges, 1e-6)
    wavelength = _SPEED_OF_LIGHT_M_S / config.carrier_frequency_hz
    transmit_gain = _db_to_linear(config.transmit_gain_dbi)
    receive_gain = _db_to_linear(receive_gain_dbi)
    noise_factor = _db_to_linear(config.noise_figure_db)
    system_loss = _db_to_linear(config.system_loss_db)
    received_power = (
        config.peak_power_w
        * transmit_gain
        * receive_gain
        * (wavelength / (4.0 * np.pi * ranges)) ** 2
        / system_loss
    )
    return received_power / (
        _BOLTZMANN_CONSTANT
        * config.noise_temperature_k
        * config.receiver_bandwidth_hz
        * noise_factor
    )


def compute_detection_probability(
    snr: float | np.ndarray, false_alarm_probability: float
) -> float | np.ndarray:
    """Compute ``Pd = Q(Q^-1(Pfa) - sqrt(SNR))`` for linear SNR values."""
    snr_values = np.asarray(snr, dtype=float)
    if not np.all(np.isfinite(snr_values)) or np.any(snr_values < 0.0):
        raise ValueError("snr must contain non-negative finite linear values.")
    if not 0.0 < false_alarm_probability < 1.0:
        raise ValueError("false_alarm_probability must be in (0, 1).")

    threshold = _STANDARD_NORMAL.inv_cdf(1.0 - false_alarm_probability)
    arguments = threshold - np.sqrt(snr_values)
    probability = 0.5 * np.vectorize(erfc)(arguments / np.sqrt(2.0))
    probability = np.clip(probability.astype(float), 0.0, 1.0)
    return float(probability) if probability.ndim == 0 else probability


def compute_combined_detection_probability(probabilities: np.ndarray) -> float:
    """Return cooperative ``Pd = 1 - product(1 - Pd_j)`` under independence."""
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("probabilities must be a non-empty one-dimensional array.")
    if not np.all(np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("probabilities must be finite values in [0, 1].")
    return float(1.0 - np.prod(1.0 - values))


def _validate_detection_config(config: DetectionConfig) -> None:
    if not isinstance(config, DetectionConfig):
        raise TypeError("config must be a DetectionConfig.")
    for name in ("peak_power_w", "carrier_frequency_hz", "receiver_bandwidth_hz", "noise_temperature_k"):
        value = float(getattr(config, name))
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"config.{name} must be a positive finite number.")
    for name in ("transmit_gain_dbi", "noise_figure_db", "system_loss_db"):
        if not np.isfinite(float(getattr(config, name))):
            raise ValueError(f"config.{name} must be finite.")
    if not 0.0 < config.false_alarm_probability < 1.0:
        raise ValueError("config.false_alarm_probability must be in (0, 1).")


def _db_to_linear(value: float | np.ndarray) -> np.ndarray:
    return np.power(10.0, np.asarray(value, dtype=float) / 10.0)


def _as_positions(values: np.ndarray, name: str) -> np.ndarray:
    positions = np.asarray(values, dtype=float)
    if positions.shape == (2,):
        positions = positions[None, :]
    if positions.ndim != 2 or positions.shape[1] not in (2, 3):
        raise ValueError(f"{name} must have shape (N, 2) or (N, 3).")
    if not np.all(np.isfinite(positions)):
        raise ValueError(f"{name} must contain only finite values.")
    return positions


def _as_position(values: np.ndarray, name: str) -> np.ndarray:
    position = np.asarray(values, dtype=float)
    if position.shape not in ((2,), (3,)) or not np.all(np.isfinite(position)):
        raise ValueError(f"{name} must be a finite position with shape (2,) or (3,).")
    return position


def _per_detector_values(values: float | np.ndarray, count: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim == 0:
        result = np.full(count, result.item(), dtype=float)
    if result.shape != (count,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be finite scalar or have one value per detector.")
    return result
