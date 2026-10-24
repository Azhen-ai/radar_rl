import os

# Match the portable trainer's Windows Anaconda compatibility setting before
# importing Torch alongside NumPy/MKL during the test collection phase.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch
import pytest

from radar_rl.algorithms.JointPPO import JointTransformerActor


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
