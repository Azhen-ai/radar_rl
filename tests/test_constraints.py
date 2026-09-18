"""Tests for the deployment constraints."""

import numpy as np

from radar_rl.constraints import (
    check_minimum_spacing,
    check_reachability,
    check_threat_zone,
    evaluate_constraints,
)
from radar_rl.dataclasss import ConstraintEvaluationInput


def test_reachability_uses_initial_position_speed_and_horizon():
    initial = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    planned = np.array([[20.0, 0.0, 0.0], [10.0, 15.0, 0.0]])

    assert check_reachability(initial, planned, [10.0, 7.5], 2.0)
    assert not check_reachability(initial, planned, [9.0, 7.5], 2.0)


def test_threat_zone_and_minimum_spacing_allow_boundary():
    positions = np.array([[100.0, 0.0, 0.0], [-100.0, 0.0, 0.0]])

    assert check_threat_zone(positions, [0.0, 0.0, 0.0], 100.0)
    assert check_minimum_spacing(positions, 200.0)
    assert not check_threat_zone(positions, [0.0, 0.0, 0.0], 100.1)
    assert not check_minimum_spacing(positions, 200.1)


def test_evaluate_constraints_returns_reward_compatible_mapping():
    initial = np.array([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]])
    planned = np.array([[30.0, 0.0, 0.0], [100.0, 40.0, 0.0]])

    evaluation_input = ConstraintEvaluationInput(
        initial_detector_positions=initial,
        planned_detector_positions=planned,
        max_speeds=10.0,
        time_horizon=3.0,
        target_position=[0.0, 0.0, 0.0],
        threat_radius=50.0,
        min_detector_spacing=80.0,
    )
    result = evaluate_constraints(evaluation_input)

    assert result.as_dict() == {
        "reachable": False,
        "outside_threat_zone": False,
        "minimum_spacing": True,
    }
    assert not result.feasible
