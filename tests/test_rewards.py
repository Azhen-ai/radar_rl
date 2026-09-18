import pytest

from radar_rl.reward import FixedWeightReward, TaskAdaptiveReward


def test_fixed_weight_reward_normalizes_components_and_applies_constraints():
    reward = FixedWeightReward(
        {"detection": 2.0, "localization": 1.0, "spoofing": 1.0},
        rmse_reference=100.0,
        constraint_penalty=3.0,
    )
    result = reward.evaluate(
        {
            "detection_probability": 0.8,
            "localization_rmse": 100.0,
            "spoofing_probability": 0.25,
            "constraints": {"reachable": True, "spacing": False},
        }
    )
    assert result.components == {"detection": 0.8, "localization": 0.5, "spoofing": 0.75}
    assert result.weights == {"detection": 0.5, "localization": 0.25, "spoofing": 0.25}
    assert result.constraint_penalty == 3.0
    assert result.reward == pytest.approx(0.7125 - 3.0)


def test_task_adaptive_reward_prioritizes_largest_unmet_requirement():
    reward = TaskAdaptiveReward(
        {"detection": 0.9, "localization": 100.0, "spoofing": 0.1},
        temperature=1.0,
    )
    result = reward.evaluate(
        {"detection_probability": 0.9, "localization_rmse": 300.0, "spoofing_probability": 0.1}
    )
    assert result.gaps == {"detection": 0.0, "localization": 2.0, "spoofing": 0.0}
    assert result.weights["localization"] > result.weights["detection"]
    assert result.weights["localization"] > result.weights["spoofing"]
    assert sum(result.weights.values()) == pytest.approx(1.0)


def test_adaptive_reward_handles_infinite_rmse_without_nan_weights():
    reward = TaskAdaptiveReward({"detection": 0.9, "localization": 100.0, "spoofing": 0.1})
    result = reward.evaluate({"pd": 0.5, "rmse": float("inf"), "p_spoof": 0.5})
    assert result.components["localization"] == 0.0
    assert result.weights["localization"] > result.weights["detection"]


def test_reward_rejects_invalid_probabilities():
    with pytest.raises(ValueError, match="spoofing_probability"):
        FixedWeightReward().evaluate({"pd": 0.5, "rmse": 2.0, "p_spoof": 1.1})
