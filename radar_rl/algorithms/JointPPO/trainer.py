"""PPO optimisation for the autoregressive joint policy."""

from __future__ import annotations

import torch
from torch import nn

from .buffer import JointRolloutBuffer
from .model import CentralizedCritic, JointTransformerActor, SafetyCritic


class JointPPO:
    def __init__(self, actor: JointTransformerActor, critic: CentralizedCritic, *, learning_rate: float = 3e-4, clip_ratio: float = 0.2, value_coef: float = 0.5, entropy_coef: float = 0.01, residual_entropy_coef: float | None = None, residual_std_target: float | None = None, residual_std_penalty: float = 0.0, safety_critic: SafetyCritic | None = None, safety_threshold: float = 0.1, safety_loss_coef: float = 0.0, intervention_loss_coef: float = 0.0, max_grad_norm: float = 0.5, target_kl: float | None = 0.02, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device); self.actor, self.critic = actor.to(self.device), critic.to(self.device)
        self.clip_ratio, self.value_coef, self.entropy_coef, self.max_grad_norm = clip_ratio, value_coef, entropy_coef, max_grad_norm
        self.residual_entropy_coef = entropy_coef if residual_entropy_coef is None else float(residual_entropy_coef)
        self.residual_std_target = None if residual_std_target is None else float(residual_std_target)
        self.residual_std_penalty = float(residual_std_penalty)
        self.safety_critic = None if safety_critic is None else safety_critic.to(self.device)
        self.safety_threshold, self.safety_loss_coef = float(safety_threshold), float(safety_loss_coef)
        self.intervention_loss_coef = float(intervention_loss_coef)
        if self.residual_entropy_coef < 0.0 or self.residual_std_penalty < 0.0:
            raise ValueError("residual entropy and standard-deviation penalties must be non-negative.")
        if self.residual_std_target is not None and self.residual_std_target <= 0.0:
            raise ValueError("residual_std_target must be positive when configured.")
        if not 0.0 <= self.safety_threshold <= 1.0 or self.safety_loss_coef < 0.0 or self.intervention_loss_coef < 0.0:
            raise ValueError("invalid safety threshold or loss coefficient.")
        if target_kl is not None and (not isinstance(target_kl, (int, float)) or target_kl <= 0.0):
            raise ValueError("target_kl must be a positive number or None.")
        self.target_kl = None if target_kl is None else float(target_kl)
        parameters = list(actor.parameters()) + list(critic.parameters())
        if self.safety_critic is not None:
            parameters += list(self.safety_critic.parameters())
        self.optimizer = torch.optim.Adam(parameters, lr=learning_rate)

    @torch.no_grad()
    def act(self, observations, physical_directions, global_state=None, *, task_weights=None, deterministic=False):
        actions, log_probs = self.actor.sample_actions(observations, physical_directions, task_weights=task_weights, global_context=global_state, deterministic=deterministic)
        value = self.critic(observations, physical_directions, global_state)
        return actions, log_probs, value

    @torch.no_grad()
    def action_diagnostics(self, observations, physical_directions, actions, *, task_weights=None, global_state=None) -> dict[str, torch.Tensor]:
        """Return distribution diagnostics for an already sampled joint action."""
        weight_distribution, residual_distribution = self.actor(observations, physical_directions, actions, task_weights=task_weights, global_context=global_state)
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
        metrics = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "weight_entropy": 0.0, "residual_entropy": 0.0, "residual_std_penalty": 0.0, "safety_critic_loss": 0.0, "safety_risk": 0.0, "safety_hinge_loss": 0.0, "intervention_loss": 0.0, "ppo_sample_fraction": 0.0, "approx_kl": 0.0}; updates = 0
        early_stopped = False
        for _ in range(epochs):
            for indices in torch.randperm(size, device=self.device).split(minibatch_size):
                obs, directions, actions = batch["observations"][indices], batch["physical_directions"][indices], batch["actions"][indices]
                globals_ = batch.get("global_states"); globals_ = None if globals_ is None else globals_[indices]
                task_weights = batch.get("task_weights"); task_weights = None if task_weights is None else task_weights[indices]
                interventions = batch["interventions"][indices]
                new_per_agent, weight_entropy_per_agent, residual_entropy_per_agent, residual_std = self.actor.evaluate_actions(obs, directions, actions, task_weights=task_weights, global_context=globals_)
                new_joint = new_per_agent.sum(dim=-1)
                ratio = torch.exp(new_joint - batch["old_log_probs"][indices])
                surrogate = torch.minimum(ratio * advantages[indices], ratio.clamp(1 - self.clip_ratio, 1 + self.clip_ratio) * advantages[indices])
                ppo_mask = (~interventions).float()
                ppo_count = ppo_mask.sum().clamp_min(1.0)
                actor_loss = -(surrogate * ppo_mask).sum() / ppo_count; values = self.critic(obs, directions, globals_)
                critic_loss = nn.functional.mse_loss(values, batch["returns"][indices])
                # A filtered transition was executed with a different action.
                # Keep it out of every PPO-policy term, not only the ratio.
                weight_entropy = (weight_entropy_per_agent.sum(dim=-1) * ppo_mask).sum() / ppo_count
                residual_entropy = (residual_entropy_per_agent.sum(dim=-1) * ppo_mask).sum() / ppo_count
                std_penalty = torch.zeros((), device=self.device)
                if self.residual_std_target is not None and self.residual_std_penalty:
                    # The last bounded-Normal component controls movement
                    # fraction; the configured residual target applies only
                    # to the two directional residual coordinates.
                    per_transition_std_penalty = (residual_std[..., :2] - self.residual_std_target).square().mean(dim=(1, 2))
                    std_penalty = self.residual_std_penalty * (per_transition_std_penalty * ppo_mask).sum() / ppo_count
                safety_critic_loss = torch.zeros((), device=self.device)
                safety_risk = torch.zeros((), device=self.device)
                safety_hinge = torch.zeros((), device=self.device)
                intervention_loss = torch.zeros((), device=self.device)
                if self.safety_critic is not None:
                    raw_risk = self.safety_critic(obs, directions, actions.detach(), globals_)
                    safety_critic_loss = nn.functional.binary_cross_entropy(raw_risk, batch["safety_labels"][indices])
                    # The critic is held fixed for the actor safety gradient;
                    # gradients still flow through differentiable mean actions.
                    for parameter in self.safety_critic.parameters():
                        parameter.requires_grad_(False)
                    predicted_actions = self.actor.mean_actions(obs, directions, task_weights=task_weights, global_context=globals_)
                    safety_risks = self.safety_critic(obs, directions, predicted_actions, globals_)
                    safety_risk = safety_risks.mean()
                    # Apply the threshold per transition.  A low-risk sample
                    # must not hide an unsafe one by lowering the batch mean.
                    safety_hinge = torch.relu(safety_risks - self.safety_threshold).mean()
                    safe_actions = batch["safe_actions"][indices]
                    intervention_loss = ((predicted_actions - safe_actions).square().mean(dim=(1, 2)) * interventions.float()).sum() / interventions.float().sum().clamp_min(1.0)
                    for parameter in self.safety_critic.parameters():
                        parameter.requires_grad_(True)
                loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * weight_entropy - self.residual_entropy_coef * residual_entropy + std_penalty + safety_critic_loss + self.safety_loss_coef * safety_hinge + self.intervention_loss_coef * intervention_loss
                self.optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), self.max_grad_norm); self.optimizer.step()
                approximate_kl = ((batch["old_log_probs"][indices] - new_joint) * ppo_mask).sum().div(ppo_count).item()
                metrics["actor_loss"] += actor_loss.item(); metrics["critic_loss"] += critic_loss.item(); metrics["entropy"] += (weight_entropy + residual_entropy).item(); metrics["weight_entropy"] += weight_entropy.item(); metrics["residual_entropy"] += residual_entropy.item(); metrics["residual_std_penalty"] += std_penalty.item(); metrics["safety_critic_loss"] += safety_critic_loss.item(); metrics["safety_risk"] += safety_risk.item(); metrics["safety_hinge_loss"] += safety_hinge.item(); metrics["intervention_loss"] += intervention_loss.item(); metrics["ppo_sample_fraction"] += ppo_mask.mean().item(); metrics["approx_kl"] += approximate_kl; updates += 1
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
