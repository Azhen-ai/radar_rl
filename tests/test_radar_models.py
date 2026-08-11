"""Tests for cooperative detection and 2-D TDOA localisation models."""

import numpy as np

from radar_rl.models import DetectionConfig, LocalizationConfig
from radar_rl.radar.detection import (
    compute_combined_detection_probability,
    compute_detection_probability,
    compute_snr,
)
from radar_rl.radar.localization import (
    compute_fim,
    compute_localization_rmse,
    compute_tdoa,
)


def test_detection_snr_and_probability_decrease_with_range():
    config = DetectionConfig(
        peak_power_w=1.4e6,
        transmit_gain_dbi=20.0,
        receive_gain_dbi=20.0,
        carrier_frequency_hz=3e9,
        receiver_bandwidth_hz=4e6,
        noise_figure_db=1.8,
        false_alarm_probability=1e-6,
    )
    snr = compute_snr([[1_000.0, 0.0, 0.0], [2_000.0, 0.0, 0.0]], [0.0, 0.0, 0.0], config)
    probability = compute_detection_probability(np.array([1.0, 4.0]), config.false_alarm_probability)

    assert snr[0] > snr[1] > 0.0
    assert probability[1] > probability[0] >= 0.0
    combined = compute_combined_detection_probability(probability)
    assert combined >= max(probability)
    assert combined <= 1.0


def test_tdoa_fim_and_rmse_for_non_collinear_three_radar_geometry():
    receivers = np.array([[-1_000.0, -1_000.0, 1_000.0], [1_000.0, -1_000.0, 1_000.0], [0.0, 1_000.0, 1_000.0]])
    target = np.array([0.0, 0.0, 0.0])
    config = LocalizationConfig(signal_bandwidth_hz=4e6)

    tdoa = compute_tdoa(receivers, target)
    fim = compute_fim(receivers, target, [100.0, 100.0, 100.0], config)
    rmse = compute_localization_rmse(receivers, target, [100.0, 100.0, 100.0], config)

    assert tdoa.shape == (2,)
    assert fim.shape == (2, 2)
    assert np.linalg.matrix_rank(fim) == 2
    assert np.isfinite(rmse) and rmse > 0.0


def test_2d_tdoa_reports_infinite_rmse_for_singular_geometry():
    receivers = np.array([[-1_000.0, 0.0], [1_000.0, 0.0], [2_000.0, 0.0]])
    config = LocalizationConfig(signal_bandwidth_hz=4e6)

    rmse = compute_localization_rmse(receivers, [0.0, 0.0], [100.0, 100.0, 100.0], config)

    assert rmse == float("inf")
