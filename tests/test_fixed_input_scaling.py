import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from radar_rl.environment import RadarEnvironment
from scripts.train_jointppo import load_config, build_agent, run_training

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("config_name,parent", [
    ("fw_fusion_scaled_inputs.yaml", "fw_fusion_autoregressive.yaml"),
    ("fw_direct_action_scaled_inputs.yaml", "fw_direct_action.yaml"),
])
def test_scaling_changes_only_network_coordinates_and_time(config_name, parent):
    config = load_config(ROOT / "configs" / config_name)
    original = load_config(ROOT / "configs" / parent)
    scaled_env, raw_env = RadarEnvironment(config), RadarEnvironment(original)
    scaled, raw = scaled_env.reset(seed=31001, joint=True), raw_env.reset(seed=31001, joint=True)
    agent = build_agent(config, scaled, "cpu")
    for step in range(2):
        expected_obs = raw.observations.copy()
        expected_obs[:, :4] /= 10000
        expected_obs[:, 4] /= config["task"]["max_steps"]
        expected_global = raw.global_state.copy()
        expected_global[:8] /= 10000
        np.testing.assert_array_equal(scaled.observations, expected_obs)
        np.testing.assert_array_equal(scaled.global_state, expected_global)
        for name in ("physical_features", "physical_directions", "detector_positions", "target_position_enu",
                     "action_distances_m", "threat_margins_m", "threat_margin_rates_mps"):
            np.testing.assert_array_equal(getattr(scaled, name), getattr(raw, name))
        assert scaled.policy_observations.shape == raw.policy_observations.shape == (3,12)
        actions = agent.act(scaled, deterministic=True)
        scaled, reward_scaled, ts, xs, _ = scaled_env.step(actions, joint=True)
        raw, reward_raw, tr, xr, _ = raw_env.step(actions, joint=True)
        assert reward_scaled == reward_raw and (ts,xs) == (tr,xr)
    assert scaled.observations[0,4] == .02


@pytest.mark.parametrize("scale", [0, -1, float("inf"), float("nan")])
def test_invalid_position_scales_are_rejected(scale):
    config = load_config(ROOT / "configs/fw_fusion_scaled_inputs.yaml")
    config["training"]["joint_ppo"]["input_scaling"]["position_scale_m"] = scale
    with pytest.raises(ValueError, match="positive and finite"):
        RadarEnvironment(config).reset(seed=42, joint=True)


def test_compact_layout_requires_separate_experiment():
    config = load_config(ROOT / "configs/fw_fusion_scaled_inputs.yaml")
    config["training"]["joint_ppo"]["input_layout"] = "compact_relative_v1"
    with pytest.raises(ValueError, match="full_v1"):
        RadarEnvironment(config).reset(seed=42, joint=True)


@pytest.mark.parametrize("name", ["fw_fusion_scaled_inputs.yaml", "fw_direct_action_scaled_inputs.yaml"])
def test_scaled_training_validation_and_checkpoint_config(tmp_path, name):
    import torch
    config = load_config(ROOT / "configs" / name)
    config["task"]["max_steps"] = 3
    joint = config["training"]["joint_ppo"]
    joint.update(hidden_dim=16, num_layers=1, num_heads=2, critic_hidden_dim=16,
                 rollout_episodes=2, update_epochs=1, save_interval=2)
    config["training"]["validation"].update(id_seeds=[10001], ood_seeds=[20001])
    args = SimpleNamespace(episodes=2, device="cpu", resume=None, output_root=tmp_path,
                           config=ROOT / "configs" / name)
    result = run_training(args, copy.deepcopy(config), seed=42)
    saved = torch.load(Path(result["run_dir"]) / "latest.pt", weights_only=False)
    restored_env = RadarEnvironment(saved["config"])
    restored_state = restored_env.reset(seed=31001, joint=True)
    expected = RadarEnvironment(config).reset(seed=31001, joint=True)
    np.testing.assert_array_equal(restored_state.policy_observations, expected.policy_observations)
    np.testing.assert_array_equal(restored_state.global_state, expected.global_state)
    restored = build_agent(saved["config"], restored_state, "cpu")
    restored.policy.actor.load_state_dict(saved["actor"])
    assert restored.direct_action == ("direct_action" in name)
    assert np.isfinite(result["best_selection_value"])
