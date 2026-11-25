"""Networks used by the first JointPPO implementation."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.distributions import Dirichlet, Normal


class SquashedNormal:
    """A ``tanh``-transformed diagonal Normal distribution.

    The policy stores and scores bounded policy coordinates before the
    deterministic direction/step action map. ``entropy`` is a reparameterised one-sample
    estimate of the transformed distribution entropy; Normal has no closed
    form entropy after ``tanh``.
    """

    _eps = 1e-6

    def __init__(self, mean: Tensor, std: Tensor) -> None:
        self.base_dist = Normal(mean, std)

    @property
    def mean(self) -> Tensor:
        return torch.tanh(self.base_dist.mean)

    @property
    def scale(self) -> Tensor:
        """Latent-Normal standard deviation, retained for diagnostics."""
        return self.base_dist.scale

    def sample(self) -> Tensor:
        return torch.tanh(self.base_dist.sample())

    def log_prob(self, value: Tensor) -> Tensor:
        value = value.clamp(-1.0 + self._eps, 1.0 - self._eps)
        latent = torch.atanh(value)
        # Change of variables: log p(tanh(z)) = log p(z) - log|dy/dz|.
        log_jacobian = torch.log1p(-value.square())
        return self.base_dist.log_prob(latent) - log_jacobian

    def entropy(self) -> Tensor:
        latent = self.base_dist.rsample()
        value = torch.tanh(latent)
        return -self.log_prob(value)


def combine_physical_directions(weights: Tensor, physical_directions: Tensor, eps: float = 1e-8) -> Tensor:
    """Turn the three learned weights into one normalized movement direction.

    ``physical_directions`` may be packed as ``(..., 3 * coordinate_dim)``
    (the standard 2-D form is six values) or shaped as
    ``(..., 3, coordinate_dim)``.  A zero resultant remains zero rather than
    producing NaNs.
    """
    weights = torch.as_tensor(weights)
    directions = torch.as_tensor(physical_directions, dtype=weights.dtype, device=weights.device)
    if weights.shape[-1] != 3:
        raise ValueError("weights must contain [w_det, w_loc, w_spoof].")
    if directions.ndim == weights.ndim and directions.shape[:-1] == weights.shape[:-1]:
        if directions.shape[-1] % 3:
            raise ValueError("packed physical_directions length must be divisible by 3.")
        directions = directions.reshape(*directions.shape[:-1], 3, directions.shape[-1] // 3)
    if directions.ndim != weights.ndim + 1 or directions.shape[:-2] != weights.shape[:-1] or directions.shape[-2] != 3:
        raise ValueError("physical_directions must end in (3, coordinate_dim).")
    resultant = (weights.unsqueeze(-1) * directions).sum(dim=-2)
    return resultant / resultant.norm(dim=-1, keepdim=True).clamp_min(eps)


class JointTransformerActor(nn.Module):
    """Autoregressive policy with optional physics inputs/action composition.

    Legacy layouts interleave states/actions or add previous actions to states.
    The state-prefix layout reads all states bidirectionally before causal
    action queries. No layout exposes the current or future action to its
    prediction. Direct-heading mode predicts angle and movement fraction.
    """

    def __init__(
        self,
        observation_dim: int,
        *,
        num_agents: int,
        physical_direction_dim: int = 6,
        weight_dim: int = 3,
        residual_dim: int = 2,
        movement_dim: int = 1,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.0,
        concentration_floor: float = 0.05,
        min_residual_std: float = 0.05,
        max_residual_std: float | None = None,
        task_cross_attention: bool = False,
        task_attention_heads: int | None = None,
        architecture: str = "additive_previous_action",
        global_context_dim: int = 0,
        action_parameterization: str = "physical_fusion",
    ) -> None:
        super().__init__()
        if action_parameterization not in {"physical_fusion", "direct", "direct_heading"}:
            raise ValueError("Unknown action_parameterization")
        self.action_parameterization = action_parameterization
        self.direct_action = action_parameterization in {"direct", "direct_heading"}
        self.heading_action = action_parameterization == "direct_heading"
        if self.heading_action:
            residual_dim = 1
        if min(observation_dim, num_agents, physical_direction_dim, weight_dim, residual_dim, movement_dim, hidden_dim, num_layers, num_heads) <= 0:
            raise ValueError("network dimensions must be positive.")
        if not isinstance(global_context_dim, int) or global_context_dim < 0:
            raise ValueError("global_context_dim must be a non-negative integer.")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        self.observation_dim, self.num_agents = observation_dim, num_agents
        self.global_context_dim = global_context_dim
        if architecture not in {"additive_previous_action", "fusion_action_tokens", "state_prefix_action_tokens"}:
            raise ValueError("Unknown actor architecture.")
        self.architecture = architecture
        if weight_dim != 3:
            raise ValueError("weight_dim must be 3 for [w_det, w_loc, w_spoof].")
        self.physical_direction_dim = 0 if self.direct_action else physical_direction_dim
        self.weight_dim, self.residual_dim, self.movement_dim = (0 if self.direct_action else weight_dim), residual_dim, movement_dim
        # The final bounded component is a movement-fraction logit.  Mapping
        # it from [-1, 1] to [0, 1] lets the policy reproduce a filter's
        # shortest safe destination rather than only its heading.
        self.action_dim = self.weight_dim + residual_dim + movement_dim
        if not math.isfinite(min_residual_std) or min_residual_std <= 0.0:
            raise ValueError("min_residual_std must be a positive finite number.")
        if max_residual_std is not None and (not math.isfinite(max_residual_std) or max_residual_std <= min_residual_std):
            raise ValueError("max_residual_std must be finite and greater than min_residual_std, or None.")
        self.concentration_floor = concentration_floor
        self.min_residual_std = float(min_residual_std)
        self.max_residual_std = None if max_residual_std is None else float(max_residual_std)
        self.task_cross_attention = bool(task_cross_attention)
        self.task_attention_heads = num_heads if task_attention_heads is None else int(task_attention_heads)
        if self.task_cross_attention and (self.task_attention_heads <= 0 or hidden_dim % self.task_attention_heads):
            raise ValueError("task_attention_heads must divide hidden_dim when task_cross_attention is enabled.")
        if self.architecture == "additive_previous_action":
            self.observation_embedding = nn.Linear(observation_dim, hidden_dim)
            if not self.direct_action:
                self.direction_embedding = nn.Linear(physical_direction_dim, hidden_dim)
            self.previous_action_embedding = nn.Linear(self.action_dim, hidden_dim)
            self.agent_embedding = nn.Embedding(num_agents, hidden_dim)
        else:
            # Keep state modalities separate until fusion.  The interleaved
            # action tokens make prior joint decisions explicit Transformer
            # inputs rather than adding only a_{i-1} to state token i.
            self.observation_encoder = nn.Sequential(nn.Linear(observation_dim, hidden_dim), nn.GELU())
            if not self.direct_action:
                self.direction_encoder = nn.Sequential(nn.Linear(physical_direction_dim, hidden_dim), nn.GELU())
            self.agent_embedding = nn.Embedding(num_agents, hidden_dim)
            self.fusion = nn.Sequential(
                nn.Linear((2 if self.direct_action else 3) * hidden_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim)
            )
            self.action_embedding = nn.Sequential(nn.Linear(self.action_dim, hidden_dim), nn.GELU())
            self.token_type_embedding = nn.Embedding(2, hidden_dim)  # state / action
            self.sequence_position_embedding = nn.Embedding(2 * num_agents, hidden_dim)
        if self.task_cross_attention:
            self.task_weight_embedding = nn.Linear(1, hidden_dim)
            self.task_embedding = nn.Embedding(3, hidden_dim)
            self.task_cross_attention_layer = nn.MultiheadAttention(hidden_dim, self.task_attention_heads, batch_first=True)
            self.task_attention_norm = nn.LayerNorm(hidden_dim)
        block = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=4 * hidden_dim,
            dropout=dropout, batch_first=True, activation="gelu", norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(block, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.global_context_embedding = None if global_context_dim == 0 else nn.Linear(global_context_dim, hidden_dim)
        if not self.direct_action:
            self.weight_output = nn.Linear(hidden_dim, weight_dim)
        self.residual_mean_output = nn.Linear(hidden_dim, residual_dim + movement_dim)
        self.residual_log_std_output = nn.Linear(hidden_dim, residual_dim + movement_dim)

    def forward(self, observations: Tensor, physical_directions: Tensor, actions: Tensor | None = None, *, task_weights: Tensor | None = None, global_context: Tensor | None = None, agent_order: tuple[int, ...] | None = None) -> tuple[Dirichlet | None, SquashedNormal]:
        """Return optional Dirichlet weights and bounded Gaussian coordinates.

        Inputs are ``(batch, agents, features)``; unbatched ``(agents,
        features)`` inputs are accepted too.  ``actions`` contains the actual
        joint actions and is internally shifted right with an all-zero START
        embedding.
        """
        observations, physical_directions, actions, squeezed = self._inputs(observations, physical_directions, actions)
        batch, agents, _ = observations.shape
        if agent_order is None:
            ids = torch.arange(agents, device=observations.device).expand(batch, -1)
        else:
            if len(agent_order) != agents or sorted(agent_order) != list(range(agents)):
                raise ValueError("agent_order must be a permutation of agent indices.")
            ids = torch.as_tensor(agent_order, device=observations.device).expand(batch, -1)
        if self.architecture == "additive_previous_action":
            previous = torch.zeros_like(actions)
            previous[:, 1:] = actions[:, :-1]
            tokens = (
                self.observation_embedding(observations)
                + (0 if self.direct_action else self.direction_embedding(physical_directions))
                + self.previous_action_embedding(previous)
                + self.agent_embedding(ids)
            )
            state_indices = None
        else:
            modalities = [self.observation_encoder(observations)]
            if not self.direct_action:
                modalities.append(self.direction_encoder(physical_directions))
            modalities.append(self.agent_embedding(ids))
            state_tokens = self.fusion(torch.cat(modalities, dim=-1))
            state_type = self.token_type_embedding(torch.zeros_like(ids))
            action_type = self.token_type_embedding(torch.ones_like(ids))
            positions = torch.arange(2 * agents, device=observations.device).expand(batch, -1)
            sequence_position = self.sequence_position_embedding(positions)
            if self.architecture == "state_prefix_action_tokens":
                # Read all state tokens before autoregressive action queries.
                # Query i contains action i-1, never its own/future actions.
                previous = torch.cat((actions.new_zeros(batch, 1, self.action_dim), actions[:, :-1]), dim=1)
                queries = self.action_embedding(previous) + self.agent_embedding(ids)
                tokens = torch.cat((state_tokens + state_type + sequence_position[:, :agents],
                                    queries + action_type + sequence_position[:, agents:]), dim=1)
                state_indices = torch.arange(agents, 2 * agents, device=observations.device)
            else:
                action_tokens = self.action_embedding(actions) + self.agent_embedding(ids)
                tokens = torch.empty(batch, 2 * agents, state_tokens.shape[-1], device=observations.device)
                tokens[:, 0::2] = state_tokens + state_type + sequence_position[:, 0::2]
                tokens[:, 1::2] = action_tokens + action_type + sequence_position[:, 1::2]
                state_indices = torch.arange(0, 2 * agents, 2, device=observations.device)
        if self.global_context_embedding is not None:
            context = self._global_context(global_context, batch, observations.device)
            # Shared values are supplied once per joint decision and embedded
            # before token processing, rather than copied into every raw
            # radar observation.
            tokens = tokens + self.global_context_embedding(context).unsqueeze(1)
        sequence_length = tokens.shape[1]
        causal_mask = torch.triu(torch.ones(sequence_length, sequence_length, device=tokens.device, dtype=torch.bool), diagonal=1)
        if self.architecture == "state_prefix_action_tokens":
            # Bidirectional state context; state tokens cannot read any action.
            causal_mask[:agents, :agents] = False
        encoded = self.transformer(tokens, mask=causal_mask)
        if state_indices is not None:
            # The distribution for a_i is read at its state token.  Causality
            # permits all preceding state/action tokens but not action token i.
            encoded = encoded[:, state_indices]
        if self.task_cross_attention:
            weights = self._task_weights(task_weights, batch, observations.device)
            task_ids = torch.arange(3, device=observations.device).expand(batch, -1)
            task_tokens = self.task_weight_embedding(weights.unsqueeze(-1)) + self.task_embedding(task_ids)
            attended, _ = self.task_cross_attention_layer(encoded, task_tokens, task_tokens, need_weights=False)
            encoded = self.task_attention_norm(encoded + attended)
        encoded = self.output_norm(encoded)
        concentration = None if self.direct_action else torch.nn.functional.softplus(self.weight_output(encoded)) + self.concentration_floor
        residual_mean = self.residual_mean_output(encoded)
        raw_residual_std = self.residual_log_std_output(encoded)
        if self.max_residual_std is not None:
            # A sigmoid interval is deliberately used instead of clamp(): once
            # clamp saturates, its zero gradient prevents PPO from reducing an
            # over-exploratory residual standard deviation later in training.
            residual_std = self.min_residual_std + (self.max_residual_std - self.min_residual_std) * torch.sigmoid(raw_residual_std)
        else:
            residual_std = torch.nn.functional.softplus(raw_residual_std) + self.min_residual_std
        return (None if self.direct_action else Dirichlet(concentration)), SquashedNormal(residual_mean, residual_std)

    def sample_actions(self, observations: Tensor, physical_directions: Tensor, *, task_weights: Tensor | None = None, global_context: Tensor | None = None, deterministic: bool = False, agent_order: tuple[int, ...] | None = None) -> tuple[Tensor, Tensor]:
        """Generate actions one radar at a time and return actions/log-probs."""
        observations, physical_directions, actions, squeezed = self._inputs(observations, physical_directions, None)
        generated_parts: list[Tensor] = []
        log_probs = []
        for agent_index in range(self.num_agents):
            generated = self._generated_prefix(generated_parts, batch=observations.shape[0], device=observations.device, dtype=observations.dtype)
            weight_distribution, residual_distribution = self(observations, physical_directions, generated, task_weights=task_weights, global_context=global_context, agent_order=agent_order)
            weights = generated.new_empty(generated.shape[0], 0) if weight_distribution is None else (weight_distribution.mean[:, agent_index] if deterministic else weight_distribution.sample()[:, agent_index])
            residual = residual_distribution.mean[:, agent_index] if deterministic else residual_distribution.sample()[:, agent_index]
            action = torch.cat((weights, residual), dim=-1)
            generated_parts.append(action)
            log_probs.append(
                (0 if weight_distribution is None else weight_distribution.log_prob(weights.unsqueeze(1)).squeeze(1)[:, agent_index])
                + residual_distribution.log_prob(residual.unsqueeze(1)).sum(dim=-1).squeeze(1)[:, agent_index]
            )
        generated = torch.stack(generated_parts, dim=1)
        result_log_probs = torch.stack(log_probs, dim=1)
        return (generated.squeeze(0), result_log_probs.squeeze(0)) if squeezed else (generated, result_log_probs)

    def mean_actions(self, observations: Tensor, physical_directions: Tensor, *, task_weights: Tensor | None = None, global_context: Tensor | None = None) -> Tensor:
        """Return differentiable autoregressive mean actions for safety loss."""
        observations, physical_directions, actions, squeezed = self._inputs(observations, physical_directions, None)
        generated_parts: list[Tensor] = []
        for agent_index in range(self.num_agents):
            generated = self._generated_prefix(generated_parts, batch=observations.shape[0], device=observations.device, dtype=observations.dtype)
            weight_distribution, residual_distribution = self(observations, physical_directions, generated, task_weights=task_weights, global_context=global_context)
            generated_parts.append(torch.cat((
                generated.new_empty(generated.shape[0], 0) if weight_distribution is None else weight_distribution.mean[:, agent_index], residual_distribution.mean[:, agent_index]
            ), dim=-1))
        generated = torch.stack(generated_parts, dim=1)
        return generated.squeeze(0) if squeezed else generated

    def evaluate_actions(self, observations: Tensor, physical_directions: Tensor, actions: Tensor, *, task_weights: Tensor | None = None, global_context: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Teacher-force saved actions and return per-agent log-probs/entropy."""
        weight_distribution, residual_distribution = self(observations, physical_directions, actions, task_weights=task_weights, global_context=global_context)
        weights, residual = actions[..., :self.weight_dim], actions[..., self.weight_dim:]
        log_prob = residual_distribution.log_prob(residual).sum(dim=-1)
        if weight_distribution is not None:
            log_prob = log_prob + weight_distribution.log_prob(weights)
        weight_entropy = torch.zeros_like(log_prob) if weight_distribution is None else weight_distribution.entropy()
        residual_entropy = residual_distribution.entropy().sum(dim=-1)
        return log_prob, weight_entropy, residual_entropy, residual_distribution.scale

    def _inputs(self, observations: Tensor, physical_directions: Tensor, actions: Tensor | None) -> tuple[Tensor, Tensor, Tensor, bool]:
        observations = torch.as_tensor(observations, dtype=torch.float32, device=self.residual_mean_output.weight.device)
        physical_directions = (observations.new_empty(*observations.shape[:-1], 0) if self.direct_action
                               else torch.as_tensor(physical_directions, dtype=torch.float32, device=observations.device))
        squeezed = observations.ndim == 2
        if squeezed:
            observations, physical_directions = observations.unsqueeze(0), physical_directions.unsqueeze(0)
        if observations.ndim != 3 or observations.shape[1:] != (self.num_agents, self.observation_dim):
            raise ValueError(f"observations must have shape (batch, {self.num_agents}, {self.observation_dim}).")
        if physical_directions.shape != (observations.shape[0], self.num_agents, self.physical_direction_dim):
            raise ValueError("physical_directions has an incompatible shape.")
        if actions is None:
            actions = torch.zeros(observations.shape[0], self.num_agents, self.action_dim, device=observations.device)
        else:
            actions = torch.as_tensor(actions, dtype=torch.float32, device=observations.device)
            if actions.ndim == 2:
                actions = actions.unsqueeze(0)
            if actions.shape != (observations.shape[0], self.num_agents, self.action_dim):
                raise ValueError("actions has an incompatible shape.")
        return observations, physical_directions, actions, squeezed

    def _task_weights(self, task_weights: Tensor | None, batch: int, device: torch.device) -> Tensor:
        if task_weights is None:
            raise ValueError("task_weights are required when task_cross_attention is enabled.")
        weights = torch.as_tensor(task_weights, dtype=torch.float32, device=device)
        if weights.ndim == 1:
            weights = weights.unsqueeze(0)
        if weights.shape != (batch, 3) or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("task_weights must have finite non-negative shape (batch, 3).")
        if not torch.allclose(weights.sum(dim=-1), torch.ones(batch, device=device), atol=1e-5):
            raise ValueError("task_weights must sum to one.")
        return weights

    def _global_context(self, global_context: Tensor | None, batch: int, device: torch.device) -> Tensor:
        if global_context is None:
            raise ValueError("global_context is required when global_context_dim is enabled.")
        context = torch.as_tensor(global_context, dtype=torch.float32, device=device)
        if context.ndim == 1:
            context = context.unsqueeze(0)
        if context.shape != (batch, self.global_context_dim) or not torch.isfinite(context).all():
            raise ValueError(f"global_context must have finite shape (batch, {self.global_context_dim}).")
        return context

    def _generated_prefix(self, generated_parts: list[Tensor], *, batch: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Build a complete action sequence without mutating an autograd input.

        ``mean_actions`` is differentiated through by the safety loss.  An
        in-place assignment into an action tensor after it enters
        ``action_embedding`` invalidates the tensor saved for backward.
        """
        completed = len(generated_parts)
        if completed:
            prefix = torch.stack(generated_parts, dim=1)
        else:
            prefix = torch.empty(batch, 0, self.action_dim, device=device, dtype=dtype)
        suffix = torch.zeros(batch, self.num_agents - completed, self.action_dim, device=device, dtype=dtype)
        return torch.cat((prefix, suffix), dim=1)


class CentralizedCritic(nn.Module):
    """MLP value function using global state plus all local/physical inputs."""

    def __init__(self, observation_dim: int, physical_direction_dim: int, num_agents: int, global_state_dim: int = 0, hidden_dim: int = 256) -> None:
        super().__init__()
        self.observation_dim, self.physical_direction_dim = observation_dim, physical_direction_dim
        self.num_agents, self.global_state_dim = num_agents, global_state_dim
        input_dim = num_agents * (observation_dim + physical_direction_dim) + global_state_dim
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, observations: Tensor, physical_directions: Tensor, global_state: Tensor | None = None) -> Tensor:
        observations = torch.as_tensor(observations, dtype=torch.float32, device=self.network[0].weight.device)
        physical_directions = torch.as_tensor(physical_directions, dtype=torch.float32, device=observations.device)
        if self.physical_direction_dim == 0:
            physical_directions = observations.new_empty(*observations.shape[:-1], 0)
        squeezed = observations.ndim == 2
        if squeezed:
            observations, physical_directions = observations.unsqueeze(0), physical_directions.unsqueeze(0)
        if observations.shape[1:] != (self.num_agents, self.observation_dim) or physical_directions.shape[1:] != (self.num_agents, self.physical_direction_dim):
            raise ValueError("critic inputs have incompatible shapes.")
        parts = [observations.flatten(1), physical_directions.flatten(1)]
        if self.global_state_dim:
            if global_state is None:
                raise ValueError("global_state is required by this critic.")
            global_state = torch.as_tensor(global_state, dtype=torch.float32, device=observations.device)
            if global_state.ndim == 1:
                global_state = global_state.unsqueeze(0)
            if global_state.shape != (observations.shape[0], self.global_state_dim):
                raise ValueError("global_state has an incompatible shape.")
            parts.append(global_state)
        return self.network(torch.cat(parts, dim=1)).squeeze(-1)


class SafetyCritic(nn.Module):
    """Estimate the probability that a raw joint action needs safety filtering."""

    def __init__(self, observation_dim: int, physical_direction_dim: int, action_dim: int, num_agents: int, global_state_dim: int = 0, hidden_dim: int = 128) -> None:
        super().__init__()
        self.observation_dim, self.physical_direction_dim = observation_dim, physical_direction_dim
        self.action_dim, self.num_agents, self.global_state_dim = action_dim, num_agents, global_state_dim
        input_dim = num_agents * (observation_dim + physical_direction_dim + action_dim) + global_state_dim
        self.network = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, observations: Tensor, physical_directions: Tensor, actions: Tensor, global_state: Tensor | None = None) -> Tensor:
        observations = torch.as_tensor(observations, dtype=torch.float32, device=self.network[0].weight.device)
        physical_directions = torch.as_tensor(physical_directions, dtype=torch.float32, device=observations.device)
        if self.physical_direction_dim == 0:
            physical_directions = observations.new_empty(*observations.shape[:-1], 0)
        actions = torch.as_tensor(actions, dtype=torch.float32, device=observations.device)
        squeezed = observations.ndim == 2
        if squeezed:
            observations, physical_directions, actions = observations.unsqueeze(0), physical_directions.unsqueeze(0), actions.unsqueeze(0)
        expected = (observations.shape[0], self.num_agents)
        if observations.shape[1:] != (self.num_agents, self.observation_dim) or physical_directions.shape != (*expected, self.physical_direction_dim) or actions.shape != (*expected, self.action_dim):
            raise ValueError("safety critic inputs have incompatible shapes.")
        parts = [observations.flatten(1), physical_directions.flatten(1), actions.flatten(1)]
        if self.global_state_dim:
            if global_state is None:
                raise ValueError("global_state is required by this safety critic.")
            global_state = torch.as_tensor(global_state, dtype=torch.float32, device=observations.device)
            if global_state.ndim == 1:
                global_state = global_state.unsqueeze(0)
            if global_state.shape != (observations.shape[0], self.global_state_dim):
                raise ValueError("global_state has an incompatible shape.")
            parts.append(global_state)
        result = torch.sigmoid(self.network(torch.cat(parts, dim=1)).squeeze(-1))
        return result.squeeze(0) if squeezed else result
