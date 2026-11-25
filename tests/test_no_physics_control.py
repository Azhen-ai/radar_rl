import copy
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pytest
import torch

from radar_rl.algorithms.JointPPO import JointTransformerActor
from radar_rl.environment import RadarEnvironment
from radar_rl.geometry import lla_to_enu
from scripts.train_jointppo import build_agent, load_config, run_training

ROOT = Path(__file__).resolve().parents[1]


def make(name="fw_no_physics.yaml"):
    config = load_config(ROOT / "configs" / name)
    config["training"]["joint_ppo"].update(hidden_dim=16, num_heads=2, num_layers=1, critic_hidden_dim=16)
    env = RadarEnvironment(config)
    state = env.reset(seed=31001, joint=True)
    return config, env, state, build_agent(config, state, "cpu")


def test_no_physics_inputs_have_no_duplicate_geometry_or_task_features():
    _, env, state, agent = make()
    position = lla_to_enu(state.detector_positions, state.reference_lla)
    np.testing.assert_allclose(state.policy_observations, position[:,:2] / 10000)
    np.testing.assert_allclose(state.global_state, [* (state.target_position_enu[:2] / 10000), 0.])
    assert state.physical_features.shape == (3,0)
    assert state.global_state.shape == (3,) and state.policy_observations.shape == (3,2)
    assert state.task_weights is None
    assert agent.policy.actor.global_context_dim == 3
    assert agent.policy.critic.network[0].in_features == 9
    assert agent.policy.safety_critic.network[0].in_features == 15
    assert not hasattr(agent.policy.actor, "direction_encoder")
    assert not hasattr(agent.policy.actor, "weight_output")
    actor = agent.policy.actor.eval()
    first = actor.mean_actions(state.policy_observations, state.physical_directions.reshape(3,6), global_context=state.global_state)
    state.physical_directions[:] = np.nan
    second = actor.mean_actions(state.policy_observations, state.physical_directions.reshape(3,6), global_context=state.global_state)
    torch.testing.assert_close(first, second, atol=0, rtol=0)
    moves, _ = agent.act_with_details(state, deterministic=True)
    value = agent.policy.critic(state.policy_observations, state.physical_directions.reshape(3,6), state.global_state)
    assert torch.isfinite(value)
    risk = agent.policy.safety_critic(state.policy_observations, state.physical_directions.reshape(3,6), first, state.global_state)
    assert torch.isfinite(risk)


def test_state_prefix_sees_all_states_without_current_or_future_action_leakage():
    torch.manual_seed(9)
    actor = JointTransformerActor(2, num_agents=3, hidden_dim=16, num_heads=2, num_layers=2,
                                 architecture="state_prefix_action_tokens", action_parameterization="direct_heading",
                                 global_context_dim=3).eval()
    obs = torch.randn(2,3,2)
    dirs = torch.randn(2,3,6)
    context = torch.randn(2,3)
    actions = torch.randn(2,3,2).tanh()
    before = actor(obs, dirs, actions, global_context=context)[1].mean
    for index in range(3):
        modified = actions.clone()
        modified[:,index:] = -.9
        after = actor(obs, dirs, modified, global_context=context)[1].mean
        torch.testing.assert_close(before[:,:index+1], after[:,:index+1], atol=1e-6, rtol=1e-6)
    changed = obs.clone()
    changed[:,2] += 5.
    after = actor(changed, dirs, actions, global_context=context)[1].mean
    assert not torch.allclose(before[:,0], after[:,0])
    sampled, logp = actor.sample_actions(obs, dirs, global_context=context)
    replay = actor.evaluate_actions(obs, dirs, sampled, global_context=context)[0]
    torch.testing.assert_close(replay, logp, atol=1e-5, rtol=1e-5)
    actor.mean_actions(obs, dirs, global_context=context).square().mean().backward()
    assert actor.residual_mean_output.weight.grad.norm() > 0


def test_heading_action_executes_angle_and_full_step_and_safe_fraction():
    _, _, state, agent = make()
    agent.safety_filter = None
    for p in agent.policy.actor.parameters():
        p.data.zero_()
    agent.policy.actor.residual_mean_output.bias.data.copy_(torch.tensor([np.arctanh(.5), 0.]))
    moves, details = agent.act_with_details(state, deterministic=True, movement_fraction_override=1.)
    assert details.actions.shape == (3,2)
    current = lla_to_enu(state.detector_positions, state.reference_lla)
    delta = np.stack([move.local_destination[:2] for move in moves]) - current[:,:2]
    np.testing.assert_allclose(delta[:,0], 0, atol=1e-4)
    np.testing.assert_allclose(delta[:,1], state.action_distances_m, atol=1e-4)
    # Put a radar just outside the threat circle and request motion into it.
    actor = agent.policy.actor
    actor.residual_mean_output.bias.data.zero_()  # heading 0 -> East
    from radar_rl.safety import ThreatZoneSafetyFilter
    from radar_rl.geometry import enu_to_lla
    positions = current.copy()
    positions[0,:2] = state.target_position_enu[:2] - [state.threat_radius_m + 10., 0.]
    state.detector_positions = enu_to_lla(positions, state.reference_lla)
    agent.safety_filter = ThreatZoneSafetyFilter(margin_m=1.)
    moves, filtered = agent.act_with_details(state, deterministic=True, movement_fraction_override=1.)
    assert filtered.intervention
    np.testing.assert_array_equal(filtered.actions[:,:1], filtered.safe_actions[:,:1])
    assert filtered.safe_actions[0,-1] < filtered.actions[0,-1]


def test_matched_physics_arm_preserves_identical_kinematic_fields_and_backbone():
    a, _, sa, no_physics = make()
    b, _, sb, physics = make("fw_physics_control.yaml")
    np.testing.assert_array_equal(sa.observations, sb.observations)
    np.testing.assert_array_equal(sa.global_state, sb.global_state[:3])
    assert sb.policy_observations.shape == (3,6) and sb.global_state.shape == (6,)
    for key in ("actor_architecture", "input_scaling", "learning_rate", "gamma", "gae_lambda", "rollout_episodes"):
        assert a["training"]["joint_ppo"][key] == b["training"]["joint_ppo"][key]
    assert no_physics.policy.actor.action_dim == 2 and physics.policy.actor.action_dim == 6
    assert physics.policy.actor.global_context_dim == 6


@pytest.mark.parametrize("name", ["fw_no_physics.yaml", "fw_physics_control.yaml"])
def test_control_training_validation_checkpoint_and_reload(tmp_path, name):
    config, _, _, _ = make(name)
    config["task"]["max_steps"] = 3
    config["training"]["joint_ppo"].update(rollout_episodes=2, save_interval=2, update_epochs=1)
    config["training"]["validation"].update(id_seeds=[10001], ood_seeds=[20001])
    args = SimpleNamespace(episodes=2, device="cpu", resume=None, output_root=tmp_path,
                           config=ROOT / "configs" / name)
    result = run_training(args, copy.deepcopy(config), seed=42)
    saved = torch.load(Path(result["run_dir"]) / "best.pt", weights_only=False)
    state = RadarEnvironment(saved["config"]).reset(seed=31001,joint=True)
    agent = build_agent(saved["config"], state, "cpu")
    agent.policy.actor.load_state_dict(saved["actor"])
    agent.policy.critic.load_state_dict(saved["critic"])
    moves, details = agent.act_with_details(state, deterministic=True, movement_fraction_override=1.)
    assert np.isfinite(details.actions).all()
    assert np.isfinite(result["best_selection_value"])
    assert details.actions.shape[-1] == (2 if name == "fw_no_physics.yaml" else 6)
