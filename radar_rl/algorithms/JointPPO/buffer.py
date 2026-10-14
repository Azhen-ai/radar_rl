"""Rollout storage and GAE for JointPPO."""

from __future__ import annotations

import numpy as np
import torch


class JointRolloutBuffer:
    def __init__(self, gamma: float = 0.99, gae_lambda: float = 0.95) -> None:
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.clear()

    def add(self, observation, physical_directions, action, log_prob, reward: float, value: float, done: bool, global_state=None, task_weights=None, *, safe_action=None, intervention: bool = False, correction_m: float = 0.0) -> None:
        has_global_state = global_state is not None
        if self._has_global_state is None:
            self._has_global_state = has_global_state
        elif has_global_state != self._has_global_state:
            raise ValueError("global_state must be supplied consistently for every transition.")
        has_task_weights = task_weights is not None
        if self._has_task_weights is None:
            self._has_task_weights = has_task_weights
        elif has_task_weights != self._has_task_weights:
            raise ValueError("task_weights must be supplied consistently for every transition.")
        self.observations.append(_array(observation).copy())
        self.physical_directions.append(_array(physical_directions).copy())
        self.actions.append(_array(action).copy())
        safe_action = action if safe_action is None else safe_action
        safe_action = _array(safe_action)
        if safe_action.shape != self.actions[-1].shape:
            raise ValueError("safe_action must have the same shape as action.")
        if not np.isfinite(correction_m) or correction_m < 0.0:
            raise ValueError("correction_m must be a non-negative finite number.")
        self.safe_actions.append(safe_action.copy())
        self.interventions.append(bool(intervention))
        self.corrections_m.append(float(correction_m))
        self.log_probs.append(float(_array(log_prob).sum()))
        self.rewards.append(float(reward)); self.values.append(float(value)); self.dones.append(bool(done))
        if has_global_state:
            self.global_states.append(_array(global_state).copy())
        if has_task_weights:
            weights = _array(task_weights)
            if weights.shape != (3,):
                raise ValueError("task_weights must have shape (3,).")
            self.task_weights.append(weights.copy())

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

    def compute_safety_labels(self, horizon: int = 1) -> None:
        """Label raw actions by whether filtering occurs within ``horizon`` steps.

        Episode boundaries are respected.  The label is deliberately based on
        filter activation, not environment termination: the filter prevents
        the unsafe transition from reaching the environment.
        """
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("horizon must be a positive integer.")
        count = len(self.interventions)
        labels = np.zeros(count, dtype=np.float32)
        for start in range(count):
            for offset in range(horizon):
                index = start + offset
                if index >= count:
                    break
                if self.interventions[index]:
                    labels[start] = 1.0
                    break
                if self.dones[index]:
                    break
        self.safety_labels = labels

    def as_tensors(self, device="cpu") -> dict[str, torch.Tensor]:
        if not len(self.rewards) or self.advantages is None:
            raise RuntimeError("add transitions and call compute_returns_and_advantages before training.")
        if self.safety_labels is None:
            raise RuntimeError("call compute_safety_labels before requesting rollout tensors.")
        batch = {"observations": torch.as_tensor(np.stack(self.observations), device=device), "physical_directions": torch.as_tensor(np.stack(self.physical_directions), device=device), "actions": torch.as_tensor(np.stack(self.actions), device=device), "safe_actions": torch.as_tensor(np.stack(self.safe_actions), device=device), "interventions": torch.as_tensor(self.interventions, dtype=torch.bool, device=device), "corrections_m": torch.as_tensor(self.corrections_m, device=device), "safety_labels": torch.as_tensor(self.safety_labels, device=device), "old_log_probs": torch.as_tensor(self.log_probs, device=device), "advantages": torch.as_tensor(self.advantages, device=device), "returns": torch.as_tensor(self.returns, device=device)}
        if self.global_states:
            batch["global_states"] = torch.as_tensor(np.stack(self.global_states), device=device)
        if self.task_weights:
            batch["task_weights"] = torch.as_tensor(np.stack(self.task_weights), device=device)
        return batch

    def clear(self) -> None:
        self.observations, self.physical_directions, self.actions, self.safe_actions, self.log_probs = [], [], [], [], []
        self.interventions, self.corrections_m, self.safety_labels = [], [], None
        self.rewards, self.values, self.dones, self.global_states, self.task_weights = [], [], [], [], []
        self.advantages = self.returns = None
        self._has_global_state = None
        self._has_task_weights = None

    def __len__(self) -> int:
        return len(self.rewards)


def _array(value) -> np.ndarray:
    """Convert tensors from rollout code without retaining an autograd graph."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=np.float32)
