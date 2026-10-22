"""环境基础测试。"""

import pytest
import numpy as np

from radar_rl.environment import RadarEnvironment
from radar_rl.geometry import lla_to_enu
from radar_rl.dataclasss import RadarAction
from radar_rl.agents import RandomAgent
from radar_rl.rollout import run_episode


def test_compute_reward_normalizes_rmse_without_detection_or_localization_weights():
    environment = RadarEnvironment()

    reward = environment.compute_reward(
        {"detection_probability": 0.8, "localization_rmse": 20.0}
    )

    assert reward == pytest.approx(0.8 / 1.02)


def test_compute_reward_applies_one_penalty_per_violated_constraint():
    environment = RadarEnvironment({"reward": {"constraint_penalty": 10.0}})

    reward = environment.compute_reward(
        {
            "pd": 0.8,
            "rmse": 20.0,
            "constraints": {"reachable": True, "outside_threat_zone": False},
        }
    )

    assert reward == pytest.approx(0.8 / 1.02 - 10.0)


def test_compute_reward_includes_anti_spoofing_when_metric_is_available():
    environment = RadarEnvironment(
        {"reward": {"rmse_reference": 100.0, "objective_weights": {
            "detection": 0.4, "localization": 0.3, "spoofing": 0.3,
        }}}
    )

    reward = environment.compute_reward(
        {"pd": 0.8, "rmse": 100.0, "p_spoof": 0.25}
    )

    assert reward == pytest.approx(0.4 * 0.8 + 0.3 * 0.5 + 0.3 * 0.75)


def test_task_adaptive_reward_is_selected_by_environment_and_exposes_diagnostics():
    environment = RadarEnvironment(
        {
            "reward": {
                "mode": "task_adaptive",
                "rmse_reference": 100.0,
                "task_adaptive": {
                    "requirements": {"detection": 0.9, "localization": 100.0, "spoofing": 0.1},
                    "temperature": 1.0,
                    "max_gap": 5.0,
                },
            }
        }
    )
    metrics = {"pd": 0.9, "rmse": 300.0, "p_spoof": 0.1}

    result = environment.reward_result(metrics)

    assert result is not None
    assert result.gaps == {"detection": 0.0, "localization": 2.0, "spoofing": 0.0}
    assert result.weights["localization"] > result.weights["detection"]
    assert environment.compute_reward(metrics) == pytest.approx(result.reward)


def test_task_context_is_appended_to_actor_and_critic_inputs_when_enabled():
    config = {
        "task_context": {"enabled": True},
        "reward": {
            "mode": "task_adaptive",
            "rmse_reference": 100.0,
            "task_adaptive": {
                "requirements": {"detection": 0.95, "localization": 10.0, "spoofing": 0.3},
                "temperature": 0.5,
                "max_gap": 5.0,
            },
        },
    }
    environment = RadarEnvironment(config)

    state = environment.reset(seed=7, joint=True)
    metrics = environment.evaluate_configuration()
    result = environment.reward_result(metrics)

    assert result is not None
    expected = np.array([
        result.gaps["detection"] / 5.0,
        result.gaps["localization"] / 5.0,
        result.gaps["spoofing"] / 5.0,
        result.weights["detection"],
        result.weights["localization"],
        result.weights["spoofing"],
    ])
    assert state.policy_observations.shape[1] == 18  # 5 local + 7 physical + 6 task context
    assert np.allclose(state.policy_observations[:, -6:], expected)
    assert np.allclose(state.global_state[-6:], expected)


def test_dynamic_weights_can_be_appended_to_critic_without_changing_actor_input():
    reward = {
        "mode": "task_adaptive",
        "rmse_reference": 100.0,
        "task_adaptive": {
            "requirements": {"detection": 0.95, "localization": 10.0, "spoofing": 0.3},
            "temperature": 0.5,
            "max_gap": 5.0,
        },
    }
    baseline = RadarEnvironment({"reward": reward}).reset(seed=7, joint=True)
    environment = RadarEnvironment({
        "reward": reward,
        "task_context": {
            "enabled": True, "actor": False, "critic": True, "features": "dynamic_weights",
        },
    })

    state = environment.reset(seed=7, joint=True)
    result = environment.reward_result(environment.evaluate_configuration())

    assert result is not None
    expected_weights = np.array([result.weights[name] for name in ("detection", "localization", "spoofing")])
    assert state.policy_observations.shape == baseline.policy_observations.shape
    assert state.global_state.shape[0] == baseline.global_state.shape[0] + 3
    assert np.allclose(state.global_state[-3:], expected_weights)


def test_cross_attention_exposes_dynamic_weights_separately_from_actor_observation():
    config = {
        "task_cross_attention": {"enabled": True},
        "reward": {
            "mode": "task_adaptive",
            "task_adaptive": {
                "requirements": {"detection": 0.95, "localization": 10.0, "spoofing": 0.3},
                "temperature": 0.5,
                "max_gap": 5.0,
            },
        },
    }
    state = RadarEnvironment(config).reset(seed=7, joint=True)

    assert state.policy_observations.shape[1] == 12
    assert state.task_weights is not None
    assert state.task_weights.shape == (3,)
    assert state.task_weights.sum() == pytest.approx(1.0)


def test_fw_cross_attention_exposes_fixed_reward_weights_as_task_tokens():
    environment = RadarEnvironment({
        "task_cross_attention": {"enabled": True},
        "reward": {
            "mode": "fixed",
            "objective_weights": {"detection": 0.4, "localization": 0.3, "spoofing": 0.3},
        },
    })
    state = environment.reset(seed=7, joint=True)

    assert state.policy_observations.shape[1] == 12
    assert state.task_weights is not None
    assert np.allclose(state.task_weights, [0.4, 0.3, 0.3])


def test_compute_reward_rejects_invalid_detection_probability():
    with pytest.raises(ValueError, match="detection_probability"):
        RadarEnvironment().compute_reward({"pd": 1.1, "rmse": 20.0})


def test_reset_uses_fixed_radars_and_a_seeded_target_circle():
    config = {
        "task": {"num_detectors": 2},
        "environment": {
            "reference_lla": [116.0, 39.9, 0.0],
            "initial_detector_positions_enu": [[-100.0, 0.0, 10.0], [100.0, 0.0, 10.0]],
            "target_spawn_center_enu": [0.0, 0.0, 20.0],
            "target_spawn_radius": 500.0,
        },
    }
    environment = RadarEnvironment(config)

    observations = environment.reset(seed=7)
    target_enu = lla_to_enu(environment.state.target_positions[0], config["environment"]["reference_lla"])

    assert len(observations) == 2
    assert [observation.detector_id for observation in observations] == [0, 1]
    assert environment.state.step_index == 0
    assert np.linalg.norm(target_enu[:2]) <= 500.0
    assert target_enu[2] == pytest.approx(20.0)

    first_target = environment.state.target_positions[0].copy()
    environment.reset(seed=7)
    assert np.allclose(environment.state.target_positions[0], first_target)


def test_step_clips_actions_updates_state_and_returns_constraint_metrics():
    config = {
        "task": {"num_detectors": 3, "dt": 1.0, "max_steps": 2},
        "environment": {
            "reference_lla": [116.0, 39.9, 0.0],
            "initial_detector_positions_enu": [
                [-1000.0, 0.0, 100.0],
                [1000.0, 0.0, 100.0],
                [0.0, 1000.0, 100.0],
            ],
            "target_spawn_center_enu": [0.0, 10_000.0, 0.0],
            "target_spawn_radius": 0.0,
            "detector_speeds": 100.0,
            "threat_radius": 500.0,
            "min_detector_spacing": 100.0,
        },
    }
    environment = RadarEnvironment(config)
    observations = environment.reset(seed=1)
    actions = [
        RadarAction(destination=observation.self_position + [0.1, 0.1, 0.0])
        for observation in observations
    ]

    next_observations, reward, terminated, truncated, info = environment.step(actions)

    assert len(next_observations) == 3
    assert environment.state.step_index == 1
    assert info["action_clipped"]
    assert info["constraints"] == {
        "reachable": True,
        "outside_threat_zone": True,
        "minimum_spacing": True,
    }
    assert np.isfinite(reward) and reward >= 0.0
    assert not terminated
    assert not truncated


def test_compute_reward_allows_infinite_rmse_for_degenerate_tdoa_geometry():
    reward = RadarEnvironment().compute_reward({"pd": 0.8, "rmse": float("inf")})

    assert reward == pytest.approx(0.0)


def test_random_agents_complete_a_three_step_rollout():
    config = {
        "task": {"num_detectors": 3, "dt": 1.0, "max_steps": 10},
        "environment": {
            "reference_lla": [116.0, 39.9, 0.0],
            "initial_detector_positions_enu": [[-5000.0, 0.0, 100.0], [5000.0, 0.0, 100.0], [0.0, 5000.0, 100.0]],
            "target_spawn_center_enu": [0.0, 20_000.0, 0.0],
            "target_spawn_radius": 0.0,
            "detector_speeds": 100.0,
            "threat_radius": 500.0,
            "min_detector_spacing": 500.0,
        },
    }
    agents = [RandomAgent(detector_id=index, seed=index) for index in range(3)]

    trajectory = run_episode(RadarEnvironment(config), agents, max_steps=3, seed=4)

    assert len(trajectory) == 3
    assert trajectory[-1]["step_index"] == 3
    assert all("reward" in transition for transition in trajectory)


def test_joint_reset_builds_physics_guided_state_and_reports_spoofing():
    environment = RadarEnvironment()

    state = environment.reset(seed=3, joint=True)
    metrics = environment.evaluate_configuration()

    assert state.physical_directions.shape == (3, 3, 2)
    assert state.physical_features.shape == (3, 7)
    assert state.threat_margins_m.shape == (3,)
    assert state.threat_margin_rates_mps.shape == (3,)
    assert state.observations.shape == (3, 5)
    assert state.action_distances_m.shape == (3,)
    assert 0.0 <= metrics["spoofing_probability"] <= 1.0
    assert np.all(np.isfinite(state.physical_directions))
