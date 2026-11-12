import copy
import os

# Match the portable trainer's Windows Anaconda compatibility setting before
# importing Torch alongside NumPy/MKL during the test collection phase.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import pytest

from radar_rl.algorithms.JointPPO import CentralizedCritic, JointPPO, JointRolloutBuffer, JointTransformerActor, SafetyCritic


def test_bounded_residual_std_keeps_a_gradient_near_its_upper_limit():
    actor = JointTransformerActor(
        observation_dim=4,
        num_agents=2,
        hidden_dim=8,
        num_layers=1,
        num_heads=2,
        min_residual_std=0.05,
        max_residual_std=0.75,
    )
    with torch.no_grad():
        actor.residual_log_std_output.weight.zero_()
        actor.residual_log_std_output.bias.fill_(12.0)

    _, residual_distribution = actor(
        torch.zeros(1, 2, 4), torch.zeros(1, 2, 6), torch.zeros(1, 2, 6)
    )
    residual_distribution.scale.sum().backward()

    assert torch.all(residual_distribution.scale < 0.75)
    assert actor.residual_log_std_output.bias.grad is not None
    assert torch.all(actor.residual_log_std_output.bias.grad > 0.0)


def test_task_cross_attention_requires_and_backpropagates_dynamic_weights():
    actor = JointTransformerActor(
        observation_dim=4,
        num_agents=3,
        hidden_dim=12,
        num_layers=1,
        num_heads=3,
        task_cross_attention=True,
        task_attention_heads=3,
    )
    observations = torch.zeros(2, 3, 4)
    directions = torch.zeros(2, 3, 6)
    actions = torch.zeros(2, 3, 6)
    task_weights = torch.tensor([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])

    weights, residual = actor(observations, directions, actions, task_weights=task_weights)
    (weights.concentration.sum() + residual.scale.sum()).backward()

    assert weights.concentration.shape == (2, 3, 3)
    assert actor.task_weight_embedding.weight.grad is not None
    with pytest.raises(ValueError, match="task_weights"):
        actor(observations, directions, actions)


def test_fusion_action_token_actor_is_causal_and_backpropagates():
    actor = JointTransformerActor(
        observation_dim=4,
        num_agents=3,
        hidden_dim=12,
        num_layers=1,
        num_heads=3,
        architecture="fusion_action_tokens",
    )
    observations = torch.randn(2, 3, 4)
    directions = torch.randn(2, 3, 6)
    actions = torch.randn(2, 3, 6).tanh()
    weights, residual = actor(observations, directions, actions)
    loss = weights.concentration.sum() + residual.scale.sum()
    loss.backward()

    assert weights.concentration.shape == (2, 3, 3)
    assert residual.mean.shape == (2, 3, 3)
    assert actor.fusion[0].weight.grad is not None
    assert actor.action_embedding[0].weight.grad is not None


def test_fusion_action_token_mean_actions_supports_autograd():
    actor = JointTransformerActor(
        observation_dim=4,
        num_agents=3,
        hidden_dim=12,
        num_layers=1,
        num_heads=3,
        architecture="fusion_action_tokens",
    )
    predicted = actor.mean_actions(torch.randn(2, 3, 4), torch.randn(2, 3, 6))
    predicted.square().mean().backward()

    assert actor.action_embedding[0].weight.grad is not None


def test_fusion_action_tokens_support_safety_ppo_update_without_inplace_autograd_error():
    actor = JointTransformerActor(
        observation_dim=4, num_agents=3, hidden_dim=12, num_layers=1,
        num_heads=3, architecture="fusion_action_tokens",
    )
    critic = CentralizedCritic(4, 6, 3, hidden_dim=16)
    safety_critic = SafetyCritic(4, 6, 6, 3, hidden_dim=12)
    policy = JointPPO(
        actor, critic, safety_critic=safety_critic, safety_loss_coef=0.5,
        intervention_loss_coef=0.25, target_kl=None,
    )
    buffer = JointRolloutBuffer()
    for index in range(3):
        weights = torch.softmax(torch.randn(3, 3), dim=-1)
        actions = torch.cat((weights, torch.randn(3, 3).tanh()), dim=-1)
        buffer.add(
            torch.randn(3, 4), torch.randn(3, 6), actions,
            torch.zeros(3), reward=1.0, value=0.0, done=index == 2,
            safe_action=torch.zeros(3, 6), intervention=index == 1,
        )
    buffer.compute_returns_and_advantages()
    buffer.compute_safety_labels(horizon=2)

    metrics = policy.update(buffer, epochs=1)

    assert metrics["updates"] == 1.0


def test_ppo_gradient_diagnostics_separate_advantage_signal_from_entropy():
    actor = JointTransformerActor(
        observation_dim=4, num_agents=3, hidden_dim=12, num_layers=1,
        num_heads=3, architecture="fusion_action_tokens",
    )
    critic = CentralizedCritic(4, 6, 3, hidden_dim=16)
    policy = JointPPO(
        actor, critic, entropy_coef=0.01, residual_entropy_coef=0.01,
        target_kl=None, ppo_gradient_diagnostics=True,
    )
    buffer = JointRolloutBuffer()
    for index in range(4):
        obs, directions = torch.randn(3, 4), torch.randn(3, 6)
        actions, log_probs, value = policy.act(obs, directions)
        buffer.add(obs, directions, actions, log_probs, float(index), value, index == 3)
    buffer.compute_returns_and_advantages()
    buffer.compute_safety_labels()
    positive_metrics = policy.update(buffer, epochs=1)
    buffer.advantages[:] = 0.0

    metrics = policy.update(buffer, epochs=1)

    assert positive_metrics["raw_advantage_std"] > 0.0
    assert positive_metrics["ppo_grad_l2_weight_head"] > 0.0
    assert positive_metrics["ppo_grad_l2_movement_mean_head"] > 0.0
    assert metrics["ppo_grad_l2_weight_head"] == 0.0
    assert metrics["ppo_grad_l2_movement_mean_head"] == 0.0
    assert metrics["total_grad_l2_weight_head"] > 0.0
    assert metrics["ppo_clipped_fraction"] == 0.0
    assert metrics["parameter_update_l2_weight_head"] > 0.0
    assert metrics["probe_weight_abs_change"] > 0.0


def test_ppo_gradient_diagnostics_do_not_change_fusion_update():
    torch.manual_seed(23)
    actor = JointTransformerActor(
        observation_dim=4, num_agents=3, hidden_dim=12, num_layers=1,
        num_heads=3, architecture="fusion_action_tokens", dropout=0.0,
    )
    critic = CentralizedCritic(4, 6, 3, hidden_dim=16)
    plain = JointPPO(copy.deepcopy(actor), copy.deepcopy(critic), target_kl=None)
    measured = JointPPO(copy.deepcopy(actor), copy.deepcopy(critic), target_kl=None, ppo_gradient_diagnostics=True)
    buffer = JointRolloutBuffer()
    for index in range(4):
        obs, directions = torch.randn(3, 4), torch.randn(3, 6)
        actions, log_probs, value = plain.act(obs, directions)
        buffer.add(obs, directions, actions, log_probs, float(index), value, index == 3)
    buffer.compute_returns_and_advantages()
    buffer.compute_safety_labels()

    torch.manual_seed(77)
    plain.update(buffer, epochs=2)
    torch.manual_seed(77)
    measured.update(buffer, epochs=2)

    for name, parameter in plain.actor.named_parameters():
        torch.testing.assert_close(parameter, dict(measured.actor.named_parameters())[name], rtol=0, atol=0)
