"""PPO optimisation for the autoregressive joint policy."""

from __future__ import annotations

import torch
from torch import nn

from .buffer import JointRolloutBuffer
from .model import CentralizedCritic, JointTransformerActor


class JointPPO:
    def __init__(self, actor: JointTransformerActor, critic: CentralizedCritic, *, learning_rate: float = 3e-4, clip_ratio: float = 0.2, value_coef: float = 0.5, entropy_coef: float = 0.01, residual_entropy_coef: float | None = None, residual_std_target: float | None = None, residual_std_penalty: float = 0.0, max_grad_norm: float = 0.5, target_kl: float | None = 0.02, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device); self.actor, self.critic = actor.to(self.device), critic.to(self.device)
        self.clip_ratio, self.value_coef, self.entropy_coef, self.max_grad_norm = clip_ratio, value_coef, entropy_coef, max_grad_norm
        self.residual_entropy_coef = entropy_coef if residual_entropy_coef is None else float(residual_entropy_coef)
        self.residual_std_target = None if residual_std_target is None else float(residual_std_target)
        self.residual_std_penalty = float(residual_std_penalty)
        if self.residual_entropy_coef < 0.0 or self.residual_std_penalty < 0.0:
            raise ValueError("residual entropy and standard-deviation penalties must be non-negative.")
        if self.residual_std_target is not None and self.residual_std_target <= 0.0:
            raise ValueError("residual_std_target must be positive when configured.")
        if target_kl is not None and (not isinstance(target_kl, (int, float)) or target_kl <= 0.0):
            raise ValueError("target_kl must be a positive number or None.")
        self.target_kl = None if target_kl is None else float(target_kl)
        self.optimizer = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=learning_rate)

    @torch.no_grad()
    def act(self, observations, physical_directions, global_state=None, *, deterministic=False):
        actions, log_probs = self.actor.sample_actions(observations, physical_directions, deterministic=deterministic)
        value = self.critic(observations, physical_directions, global_state)
        return actions, log_probs, value

    @torch.no_grad()
    def action_diagnostics(self, observations, physical_directions, actions) -> dict[str, torch.Tensor]:
        """Return distribution diagnostics for an already sampled joint action."""
        weight_distribution, residual_distribution = self.actor(observations, physical_directions, actions)
        residual_std = residual_distribution.scale
        if torch.as_tensor(observations).ndim == 2:
            residual_std = residual_std.squeeze(0)
        concentration = weight_distribution.concentration
        if torch.as_tensor(observations).ndim == 2:
            concentration = concentration.squeeze(0)
        return {"residual_std": residual_std, "dirichlet_concentration": concentration}

    def set_entropy_coef(self, value: float) -> None:
        if not isinstance(value, (int, float)) or not torch.isfinite(torch.tensor(value)) or value < 0.0:
            raise ValueError("entropy_coef must be a non-negative finite number.")
        self.entropy_coef = float(value)

    def set_entropy_coefficients(self, weight_value: float, residual_value: float) -> None:
        self.set_entropy_coef(weight_value)
        if not isinstance(residual_value, (int, float)) or not torch.isfinite(torch.tensor(residual_value)) or residual_value < 0.0:
            raise ValueError("residual entropy coefficient must be a non-negative finite number.")
        self.residual_entropy_coef = float(residual_value)

    def update(self, buffer: JointRolloutBuffer, *, epochs: int = 4, minibatch_size: int | None = None) -> dict[str, float]:
        batch = buffer.as_tensors(self.device); size = len(buffer)
        advantages = batch["advantages"]
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        minibatch_size = size if minibatch_size is None else min(minibatch_size, size)
        metrics = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "weight_entropy": 0.0, "residual_entropy": 0.0, "residual_std_penalty": 0.0, "approx_kl": 0.0}; updates = 0
        early_stopped = False
        for _ in range(epochs):
            for indices in torch.randperm(size, device=self.device).split(minibatch_size):
                obs, directions, actions = batch["observations"][indices], batch["physical_directions"][indices], batch["actions"][indices]
                globals_ = batch.get("global_states"); globals_ = None if globals_ is None else globals_[indices]
                new_per_agent, weight_entropy_per_agent, residual_entropy_per_agent, residual_std = self.actor.evaluate_actions(obs, directions, actions)
                new_joint = new_per_agent.sum(dim=-1)
                ratio = torch.exp(new_joint - batch["old_log_probs"][indices])
                surrogate = torch.minimum(ratio * advantages[indices], ratio.clamp(1 - self.clip_ratio, 1 + self.clip_ratio) * advantages[indices])
                actor_loss = -surrogate.mean(); values = self.critic(obs, directions, globals_)
                critic_loss = nn.functional.mse_loss(values, batch["returns"][indices])
                weight_entropy = weight_entropy_per_agent.sum(dim=-1).mean()
                residual_entropy = residual_entropy_per_agent.sum(dim=-1).mean()
                std_penalty = torch.zeros((), device=self.device)
                if self.residual_std_target is not None and self.residual_std_penalty:
                    std_penalty = self.residual_std_penalty * (residual_std - self.residual_std_target).square().mean()
                loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * weight_entropy - self.residual_entropy_coef * residual_entropy + std_penalty
                self.optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), self.max_grad_norm); self.optimizer.step()
                approximate_kl = (batch["old_log_probs"][indices] - new_joint).mean().item()
                metrics["actor_loss"] += actor_loss.item(); metrics["critic_loss"] += critic_loss.item(); metrics["entropy"] += (weight_entropy + residual_entropy).item(); metrics["weight_entropy"] += weight_entropy.item(); metrics["residual_entropy"] += residual_entropy.item(); metrics["residual_std_penalty"] += std_penalty.item(); metrics["approx_kl"] += approximate_kl; updates += 1
                if self.target_kl is not None and abs(approximate_kl) > self.target_kl:
                    early_stopped = True
                    break
            if early_stopped:
                break
        result = {name: value / updates for name, value in metrics.items()}
        result["entropy_coef"] = self.entropy_coef
        result["residual_entropy_coef"] = self.residual_entropy_coef
        result["updates"] = float(updates)
        result["early_stopped"] = float(early_stopped)
        return result


# Existing code referred to the algorithm generically as PPO.
PPO = JointPPO
