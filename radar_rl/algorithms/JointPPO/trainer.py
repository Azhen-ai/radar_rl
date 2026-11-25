"""PPO optimisation for the autoregressive joint policy."""

from __future__ import annotations

import torch
from torch import nn

from .buffer import JointRolloutBuffer
from .model import CentralizedCritic, JointTransformerActor, SafetyCritic


def _actor_groups(actor: JointTransformerActor) -> dict[str, list[tuple[str, slice | None]]]:
    """Parameter slices used to separate directional and movement heads."""
    groups: dict[str, list[tuple[str, slice | None]]] = {}
    prefixes = {
        "observation_encoder": ("observation_encoder.", "observation_embedding."),
        "direction_encoder": ("direction_encoder.", "direction_embedding."),
        "fusion": ("fusion.",),
        "action_encoder": ("action_embedding.", "previous_action_embedding."),
        "transformer": ("transformer.",),
        "weight_head": ("weight_output.",),
    }
    for group, choices in prefixes.items():
        groups[group] = [(name, None) for name, _ in actor.named_parameters() if name.startswith(choices)]
    for group, prefix, row_slice in (
        ("directional_mean_head", "residual_mean_output.", slice(0, actor.residual_dim)),
        ("movement_mean_head", "residual_mean_output.", slice(actor.residual_dim, None)),
        ("directional_std_head", "residual_log_std_output.", slice(0, actor.residual_dim)),
        ("movement_std_head", "residual_log_std_output.", slice(actor.residual_dim, None)),
    ):
        groups[group] = [(name, row_slice) for name, _ in actor.named_parameters() if name.startswith(prefix)]
    if actor.direct_action:
        prefix = "heading" if actor.heading_action else "raw_direction"
        groups[f"{prefix}_mean_head"] = groups.pop("directional_mean_head")
        groups[f"{prefix}_std_head"] = groups.pop("directional_std_head")
    return {name: entries for name, entries in groups.items() if entries}


def _group_norms(
    groups: dict[str, list[tuple[str, slice | None]]],
    tensors: dict[str, torch.Tensor | None],
) -> dict[str, float]:
    result = {}
    for group, entries in groups.items():
        squared = None
        for name, row_slice in entries:
            tensor = tensors.get(name)
            if tensor is not None:
                part = tensor if row_slice is None else tensor[row_slice]
                contribution = part.detach().square().sum()
                squared = contribution if squared is None else squared + contribution
        result[group] = 0.0 if squared is None else float(squared.sqrt())
    return result


class JointPPO:
    def __init__(self, actor: JointTransformerActor, critic: CentralizedCritic, *, learning_rate: float = 3e-4, clip_ratio: float = 0.2, value_coef: float = 0.5, entropy_coef: float = 0.01, residual_entropy_coef: float | None = None, residual_std_target: float | None = None, residual_std_penalty: float = 0.0, safety_critic: SafetyCritic | None = None, safety_threshold: float = 0.1, safety_loss_coef: float = 0.0, intervention_loss_coef: float = 0.0, max_grad_norm: float = 0.5, target_kl: float | None = 0.02, ppo_gradient_diagnostics: bool = False, device: str | torch.device = "cpu") -> None:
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
        self.ppo_gradient_diagnostics = bool(ppo_gradient_diagnostics)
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
        concentration = None if weight_distribution is None else weight_distribution.concentration
        if torch.as_tensor(observations).ndim == 2:
            if concentration is not None:
                concentration = concentration.squeeze(0)
        result = {"residual_std": residual_std}
        if concentration is not None:
            result["dirichlet_concentration"] = concentration
        return result

    def set_entropy_coef(self, value: float) -> None:
        if not isinstance(value, (int, float)) or not torch.isfinite(torch.tensor(value)) or value < 0.0:
            raise ValueError("entropy_coef must be a non-negative finite number.")
        self.entropy_coef = float(value)

    def set_entropy_coefficients(self, weight_value: float, residual_value: float) -> None:
        self.set_entropy_coef(weight_value)
        if not isinstance(residual_value, (int, float)) or not torch.isfinite(torch.tensor(residual_value)) or residual_value < 0.0:
            raise ValueError("residual entropy coefficient must be a non-negative finite number.")
        self.residual_entropy_coef = float(residual_value)

    @torch.no_grad()
    def _probe_mean_actions(self, observations, physical_directions, kwargs) -> torch.Tensor:
        """Measure one policy consistently without consuming dropout randomness."""
        was_training = self.actor.training
        self.actor.eval()
        try:
            return self.actor.mean_actions(observations, physical_directions, **kwargs).detach().clone()
        finally:
            self.actor.train(was_training)

    def update(self, buffer: JointRolloutBuffer, *, epochs: int = 4, minibatch_size: int | None = None) -> dict[str, float]:
        batch = buffer.as_tensors(self.device); size = len(buffer)
        advantages = batch["advantages"]
        raw_advantage_mean = float(advantages.mean()) if self.ppo_gradient_diagnostics else 0.0
        raw_advantage_std = float(advantages.std(unbiased=False)) if self.ppo_gradient_diagnostics else 0.0
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        minibatch_size = size if minibatch_size is None else min(minibatch_size, size)
        metrics = {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0, "weight_entropy": 0.0, "residual_entropy": 0.0, "residual_std_penalty": 0.0, "safety_critic_loss": 0.0, "safety_risk": 0.0, "safety_hinge_loss": 0.0, "intervention_loss": 0.0, "ppo_sample_fraction": 0.0, "approx_kl": 0.0}; updates = 0
        if self.ppo_gradient_diagnostics:
            named_actor = dict(self.actor.named_parameters())
            groups = _actor_groups(self.actor)
            before_parameters = {name: param.detach().clone() for name, param in named_actor.items()}
            probe_count = min(32, size)
            probe_obs = batch["observations"][:probe_count]
            probe_dirs = batch["physical_directions"][:probe_count]
            probe_kwargs = {}
            if "task_weights" in batch:
                probe_kwargs["task_weights"] = batch["task_weights"][:probe_count]
            if self.actor.global_context_dim:
                probe_kwargs["global_context"] = batch["global_states"][:probe_count]
            probe_before = self._probe_mean_actions(probe_obs, probe_dirs, probe_kwargs)
            gradient_sums = {f"ppo_grad_l2_{group}": 0.0 for group in groups}
            gradient_sums.update({f"total_grad_l2_{group}": 0.0 for group in groups})
            gradient_sums["ppo_clipped_fraction"] = 0.0
            gradient_sums["global_preclip_grad_l2"] = 0.0
            gradient_sums["global_grad_clip_scale"] = 0.0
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
                if self.ppo_gradient_diagnostics:
                    ppo_grads = torch.autograd.grad(actor_loss, tuple(named_actor.values()), retain_graph=True, allow_unused=True)
                    ppo_norms = _group_norms(groups, dict(zip(named_actor, ppo_grads)))
                    for group, norm in ppo_norms.items():
                        gradient_sums[f"ppo_grad_l2_{group}"] += norm
                    clipped = ((advantages[indices] > 0) & (ratio > 1 + self.clip_ratio)) | ((advantages[indices] < 0) & (ratio < 1 - self.clip_ratio))
                    gradient_sums["ppo_clipped_fraction"] += float((clipped.float() * ppo_mask).sum() / ppo_count)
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
                self.optimizer.zero_grad(); loss.backward()
                if self.ppo_gradient_diagnostics:
                    total_norms = _group_norms(groups, {name: param.grad for name, param in named_actor.items()})
                    for group, norm in total_norms.items():
                        gradient_sums[f"total_grad_l2_{group}"] += norm
                preclip_norm = nn.utils.clip_grad_norm_(list(self.actor.parameters()) + list(self.critic.parameters()), self.max_grad_norm)
                if self.ppo_gradient_diagnostics:
                    gradient_sums["global_preclip_grad_l2"] += float(preclip_norm)
                    gradient_sums["global_grad_clip_scale"] += min(1.0, self.max_grad_norm / (float(preclip_norm) + 1e-6))
                self.optimizer.step()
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
        if self.ppo_gradient_diagnostics:
            result["raw_advantage_mean"] = raw_advantage_mean
            result["raw_advantage_std"] = raw_advantage_std
            advantage_quantiles = torch.quantile(batch["advantages"], torch.tensor([0.05, 0.5, 0.95], device=self.device))
            result["raw_advantage_p05"] = float(advantage_quantiles[0])
            result["raw_advantage_median"] = float(advantage_quantiles[1])
            result["raw_advantage_p95"] = float(advantage_quantiles[2])
            result["normalized_advantage_abs_mean"] = float(advantages.abs().mean())
            result["positive_advantage_fraction"] = float((advantages > 0).float().mean())
            result.update({name: value / updates for name, value in gradient_sums.items()})
            changes = {name: param.detach() - before_parameters[name] for name, param in named_actor.items()}
            change_norms = _group_norms(groups, changes)
            parameter_norms = _group_norms(groups, before_parameters)
            for group, norm in change_norms.items():
                result[f"parameter_update_l2_{group}"] = norm
                result[f"parameter_update_relative_{group}"] = norm / max(parameter_norms[group], 1e-12)
            probe_after = self._probe_mean_actions(probe_obs, probe_dirs, probe_kwargs)
            difference = (probe_after - probe_before).abs()
            if self.actor.weight_dim:
                result["probe_weight_abs_change"] = float(difference[..., :self.actor.weight_dim].mean())
            direction_metric = ("probe_heading_logit_abs_change" if self.actor.heading_action else
                                "probe_raw_direction_abs_change" if self.actor.direct_action else "probe_directional_residual_abs_change")
            result[direction_metric] = float(difference[..., self.actor.weight_dim:self.actor.weight_dim + self.actor.residual_dim].mean())
            result["probe_movement_fraction_abs_change"] = float(difference[..., -self.actor.movement_dim:].mean() / 2)
        return result


# Existing code referred to the algorithm generically as PPO.
PPO = JointPPO
