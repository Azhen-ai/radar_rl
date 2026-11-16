"""Check gradient math, safety masking, and restoration in the diagnostic."""
import os
from pathlib import Path
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import torch

from diagnose_ppo_gradient_consistency import consistency, objective, prepare_batch, transfer
from radar_rl.algorithms.JointPPO import JointTransformerActor


def fixture_batch():
    torch.manual_seed(107)
    actor = JointTransformerActor(4, num_agents=3, hidden_dim=8, num_layers=1,
                                  num_heads=2, architecture="fusion_action_tokens")
    actor.eval()
    obs, dirs = torch.randn(7, 3, 4), torch.randn(7, 3, 6)
    with torch.no_grad():
        actions, logp = actor.sample_actions(obs, dirs)
    batch = prepare_batch(dict(observations=obs, physical_directions=dirs, actions=actions,
                               old_log_probs=logp.sum(-1), advantages=torch.randn(7),
                               interventions=torch.tensor([False, True, False, False, True, False, False])), 7)
    return actor, batch


def test_chunked_gradient_matches_training_objective_and_masks_interventions():
    actor, batch = fixture_batch()
    parameters = tuple(actor.weight_output.parameters())
    gradients, stats = objective(actor, batch, .2, 2, parameters)
    logp = actor.evaluate_actions(batch["observations"], batch["physical_directions"], batch["actions"])[0].sum(-1)
    ratio = (logp - batch["old_log_probs"]).exp()
    advantage = batch["normalized_advantages"]
    mask = (~batch["interventions"]).float()
    target = (torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage) * mask).sum() / mask.sum()
    expected = torch.autograd.grad(target, parameters)
    assert stats["valid_count"] == 5
    assert abs(stats["objective"] - float(target.detach())) < 1e-6
    for actual, reference in zip(gradients, expected):
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)
    # Changing a filtered action must not change its joint PPO contribution.
    changed = {k: v.clone() for k, v in batch.items()}
    changed["actions"][1] = changed["actions"][0]
    other, _ = objective(actor, changed, .2, 7, parameters)
    for actual, reference in zip(other, expected):
        torch.testing.assert_close(actual, reference, atol=2e-6, rtol=2e-5)


def test_consistency_distinguishes_alignment_cancellation_and_zero_vectors():
    aligned, _ = consistency(np.array([[1., 0.]] * 4))
    assert aligned["cosine_mean"] == 1
    assert aligned["cancellation_ratio"] == 1
    noise, _ = consistency(np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]]))
    assert noise["cancellation_ratio"] == 0
    assert noise["corrected_signal_power"] < 0
    zero, pairs = consistency(np.zeros((4, 2)))
    assert zero["cosine_mean"] is None
    assert all(pair["cosine"] is None for pair in pairs)


def test_transfer_restores_actor_and_small_step_improves_source():
    actor, batch = fixture_batch()
    before = {k: v.clone() for k, v in actor.state_dict().items()}
    params = tuple(actor.weight_output.parameters())
    gradients, _ = objective(actor, batch, .2, 3, params)
    vector = torch.cat([g.reshape(-1) for g in gradients]).numpy()
    rows = transfer(actor, batch, batch, vector, .2, 3, [1e-4])
    assert rows[0]["train_objective_delta"] > 0
    assert rows[1]["train_objective_delta"] < 0
    for name, value in actor.state_dict().items():
        assert torch.equal(value, before[name])
