"""Rollout storage and GAE for JointPPO."""

from __future__ import annotations

import numpy as np
import torch


class JointRolloutBuffer:
    def __init__(self, gamma: float = 0.99, gae_lambda: float = 0.95) -> None:
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.clear()

    def add(self, observation, physical_directions, action, log_prob, reward: float, value: float, done: bool, global_state=None) -> None:
        has_global_state = global_state is not None
        if self._has_global_state is None:
            self._has_global_state = has_global_state
        elif has_global_state != self._has_global_state:
            raise ValueError("global_state must be supplied consistently for every transition.")
        self.observations.append(_array(observation).copy())
        self.physical_directions.append(_array(physical_directions).copy())
        self.actions.append(_array(action).copy())
        self.log_probs.append(float(_array(log_prob).sum()))
        self.rewards.append(float(reward)); self.values.append(float(value)); self.dones.append(bool(done))
        if has_global_state:
            self.global_states.append(_array(global_state).copy())

    def compute_returns_and_advantages(self, last_value: float = 0.0) -> None:
        count = len(self.rewards)
        advantages = np.zeros(count, dtype=np.float32)
        gae = 0.0
        for index in range(count - 1, -1, -1):
            next_value = last_value if index == count - 1 else self.values[index + 1]
            nonterminal = 1.0 - float(self.dones[index])
            delta = self.rewards[index] + self.gamma * next_value * nonterminal - self.values[index]
            gae = delta + self.gamma * self.gae_lambda * nonterminal * gae
            advantages[index] = gae
        self.advantages = advantages
        self.returns = advantages + np.asarray(self.values, dtype=np.float32)

    def as_tensors(self, device="cpu") -> dict[str, torch.Tensor]:
        if not len(self.rewards) or self.advantages is None:
            raise RuntimeError("add transitions and call compute_returns_and_advantages before training.")
        batch = {"observations": torch.as_tensor(np.stack(self.observations), device=device), "physical_directions": torch.as_tensor(np.stack(self.physical_directions), device=device), "actions": torch.as_tensor(np.stack(self.actions), device=device), "old_log_probs": torch.as_tensor(self.log_probs, device=device), "advantages": torch.as_tensor(self.advantages, device=device), "returns": torch.as_tensor(self.returns, device=device)}
        if self.global_states:
            batch["global_states"] = torch.as_tensor(np.stack(self.global_states), device=device)
        return batch

    def clear(self) -> None:
        self.observations, self.physical_directions, self.actions, self.log_probs = [], [], [], []
        self.rewards, self.values, self.dones, self.global_states = [], [], [], []
        self.advantages = self.returns = None
        self._has_global_state = None

    def __len__(self) -> int:
        return len(self.rewards)


def _array(value) -> np.ndarray:
    """Convert tensors from rollout code without retaining an autograd graph."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)
