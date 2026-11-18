import os
from pathlib import Path
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pytest
import torch

from train_jointppo import ROOT, build_agent, load_config, checkpoint
from evaluate_checkpoint_curve import load_agent
from radar_rl.environment import RadarEnvironment
from radar_rl.algorithms.JointPPO import JointRolloutBuffer
from radar_rl.geometry import lla_to_enu


def build():
    torch.manual_seed(7)
    config = load_config(ROOT / "configs/fw_direct_action.yaml")
    config["task"]["max_steps"] = 3
    config["training"]["joint_ppo"].update(hidden_dim=16, num_layers=1, num_heads=2, critic_hidden_dim=16)
    env = RadarEnvironment(config)
    state = env.reset(seed=31001, joint=True)
    return build_agent(config, state, "cpu"), env, state


def test_direct_policy_and_critics_ignore_directions_and_execute_raw_heading():
    agent, env, state = build()
    actor = agent.policy.actor.eval()
    assert actor.action_dim == 3 and actor.weight_dim == 0
    assert not any("direction_encoder" in name or "weight_output" in name for name, _ in actor.named_parameters())
    first, details = agent.act_with_details(state, deterministic=True, movement_fraction_override=1.)
    critic_before = agent.policy.critic(state.policy_observations, state.physical_directions.reshape(3, 6), state.global_state)
    risk_before = agent.policy.safety_critic(state.policy_observations, state.physical_directions.reshape(3, 6), details.actions, state.global_state)
    state.physical_directions *= -47
    second, after = agent.act_with_details(state, deterministic=True, movement_fraction_override=1.)
    np.testing.assert_array_equal(details.actions, after.actions)
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a.local_destination, b.local_destination)
    torch.testing.assert_close(critic_before, agent.policy.critic(state.policy_observations, state.physical_directions.reshape(3,6), state.global_state), atol=0, rtol=0)
    torch.testing.assert_close(risk_before, agent.policy.safety_critic(state.policy_observations, state.physical_directions.reshape(3,6), details.actions, state.global_state), atol=0, rtol=0)
    assert not details.intervention
    position = lla_to_enu(state.detector_positions, state.reference_lla)
    raw = details.actions[:, :2]
    expected = raw / np.linalg.norm(raw, axis=-1, keepdims=True) * state.action_distances_m[:, None]
    np.testing.assert_allclose(np.stack([a.local_destination[:2] for a in first]) - position[:,:2], expected, atol=1e-4)
    with pytest.raises(ValueError, match="no directional residual"):
        agent.act_with_details(state, zero_directional_residual=True)


def test_direct_logprob_replay_update_and_checkpoint_roundtrip(tmp_path):
    agent, env, state = build()
    buffer = JointRolloutBuffer()
    before = agent.policy.actor.residual_mean_output.weight.detach().clone()
    for episode in range(2):
        state = env.reset(seed=31001 + episode, joint=True)
        while True:
            actions, step = agent.act_with_details(state)
            replay = agent.policy.actor.evaluate_actions(torch.as_tensor(state.policy_observations, dtype=torch.float32).unsqueeze(0),
                        torch.as_tensor(state.physical_directions.reshape(3,6), dtype=torch.float32).unsqueeze(0),
                        torch.as_tensor(step.actions, dtype=torch.float32).unsqueeze(0))[0][0]
            np.testing.assert_allclose(replay.detach().numpy(), step.log_probs, atol=1e-5)
            next_state, reward, terminated, truncated, _ = env.step(actions, joint=True)
            buffer.add(state.policy_observations, state.physical_directions.reshape(3,6), step.actions, step.log_probs,
                       reward, step.value, terminated or truncated, global_state=state.global_state,
                       safe_action=step.safe_actions, intervention=step.intervention)
            state = next_state
            if terminated or truncated:
                break
    buffer.compute_returns_and_advantages()
    buffer.compute_safety_labels()
    metrics = agent.update(buffer, epochs=1, minibatch_size=3)
    assert all(np.isfinite(value) for value in metrics.values())
    assert metrics["ppo_grad_l2_raw_direction_mean_head"] > 0
    assert not torch.equal(before, agent.policy.actor.residual_mean_output.weight)
    path = tmp_path / "direct.pt"
    checkpoint(path, agent, 1, env.config)
    loaded, _, _ = load_agent(path, "cpu", None)
    _, a = agent.act_with_details(state, deterministic=True)
    _, b = loaded.act_with_details(state, deterministic=True)
    np.testing.assert_allclose(a.actions, b.actions, atol=1e-6, rtol=1e-6)
