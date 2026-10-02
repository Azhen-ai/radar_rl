import os

# Match the portable trainer's Windows Anaconda compatibility setting before
# importing Torch alongside NumPy/MKL during the test collection phase.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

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
