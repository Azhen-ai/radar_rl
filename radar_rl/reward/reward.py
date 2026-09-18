"""Composable rewards for detection, localisation, and anti-spoofing tasks.

All three components are normalised to ``[0, 1]`` before they are combined.
This makes the fixed and task-adaptive variants directly comparable and keeps
one physical metric (notably RMSE, measured in metres) from dominating merely
because of its numerical scale.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np


_METRIC_ALIASES = {
    "detection": ("detection_probability", "pd"),
    "localization": ("localization_rmse", "rmse"),
    "spoofing": ("spoofing_probability", "p_spoof", "spoofing"),
}
_TASKS = tuple(_METRIC_ALIASES)


@dataclass(frozen=True)
class RewardResult:
    """Reward scalar plus diagnostics suitable for rollout logging."""

    reward: float
    components: dict[str, float]
    weights: dict[str, float]
    gaps: dict[str, float]
    constraint_penalty: float


class RewardFunction(ABC):
    """Base class so later reward definitions have one stable interface."""

    @abstractmethod
    def evaluate(self, metrics: Mapping[str, Any]) -> RewardResult:
        """Evaluate a metrics mapping returned by the environment."""

    def __call__(self, metrics: Mapping[str, Any]) -> float:
        return self.evaluate(metrics).reward


class FixedWeightReward(RewardFunction):
    """``sum_k lambda_k r_k`` with normalised task components.

    Detection probability is already a utility.  Localisation RMSE is mapped
    to ``1 / (1 + rmse / rmse_reference)`` and spoofing probability to
    ``1 - p_spoof`` because lower spoofing success is better.
    """

    def __init__(
        self,
        weights: Mapping[str, float] | None = None,
        *,
        rmse_reference: float = 1000.0,
        constraint_penalty: float = 0.0,
        normalize_weights: bool = True,
    ) -> None:
        self.rmse_reference = _positive(rmse_reference, "rmse_reference")
        self.constraint_penalty = _nonnegative(constraint_penalty, "constraint_penalty")
        raw = {task: 1.0 for task in _TASKS}
        if weights is not None:
            unknown = set(weights) - set(_TASKS)
            if unknown:
                raise ValueError(f"unknown reward weights: {sorted(unknown)}")
            raw.update({name: _nonnegative(value, f"weights[{name!r}]") for name, value in weights.items()})
        total = sum(raw.values())
        if normalize_weights:
            if total == 0.0:
                raise ValueError("at least one fixed reward weight must be positive.")
            raw = {name: value / total for name, value in raw.items()}
        self.weights = raw

    def evaluate(self, metrics: Mapping[str, Any]) -> RewardResult:
        components = self.components(metrics)
        penalty = self.penalty(metrics)
        reward = sum(self.weights[name] * components[name] for name in _TASKS) - penalty
        return RewardResult(float(reward), components, self.weights.copy(), {name: 0.0 for name in _TASKS}, penalty)

    def components(self, metrics: Mapping[str, Any]) -> dict[str, float]:
        pd = _probability(_metric(metrics, "detection"), "detection_probability")
        rmse = _rmse(_metric(metrics, "localization"))
        spoofing = _probability(_metric(metrics, "spoofing"), "spoofing_probability")
        return {
            "detection": pd,
            "localization": 0.0 if np.isposinf(rmse) else float(1.0 / (1.0 + rmse / self.rmse_reference)),
            "spoofing": float(1.0 - spoofing),
        }

    def penalty(self, metrics: Mapping[str, Any]) -> float:
        """Apply the configured penalty once for each failed hard constraint."""
        constraints = metrics.get("constraints", {})
        if constraints is None:
            return 0.0
        if isinstance(constraints, Mapping):
            violations = sum(not bool(value) for value in constraints.values())
        elif isinstance(constraints, (bool, np.bool_)):
            violations = int(not constraints)
        else:
            raise TypeError("metrics['constraints'] must be a bool or mapping of bools.")
        return self.constraint_penalty * violations


class TaskAdaptiveReward(FixedWeightReward):
    """Fixed metric components with softmax weights derived from task gaps.

    A task only receives a positive gap when its requirement is unmet.  The
    deterministic state-to-weight mapping avoids a time-dependent reward; the
    optional ``max_gap`` and ``temperature`` prevent abrupt switching.
    """

    def __init__(
        self,
        requirements: Mapping[str, float],
        *,
        rmse_reference: float = 1000.0,
        temperature: float = 1.0,
        max_gap: float = 10.0,
        constraint_penalty: float = 0.0,
    ) -> None:
        super().__init__({task: 1.0 for task in _TASKS}, rmse_reference=rmse_reference, constraint_penalty=constraint_penalty)
        missing, unknown = set(_TASKS) - set(requirements), set(requirements) - set(_TASKS)
        if missing or unknown:
            raise ValueError(f"requirements must contain exactly {_TASKS}; missing={sorted(missing)}, unknown={sorted(unknown)}")
        self.requirements = {
            "detection": _probability(requirements["detection"], "requirements['detection']"),
            "localization": _positive(requirements["localization"], "requirements['localization']"),
            "spoofing": _probability(requirements["spoofing"], "requirements['spoofing']"),
        }
        self.temperature = _positive(temperature, "temperature")
        self.max_gap = _positive(max_gap, "max_gap")

    def evaluate(self, metrics: Mapping[str, Any]) -> RewardResult:
        components = self.components(metrics)
        values = {
            "detection": _metric(metrics, "detection"),
            "localization": _metric(metrics, "localization"),
            "spoofing": _metric(metrics, "spoofing"),
        }
        gaps = self.task_gaps(values)
        weights = _softmax_weights(gaps, self.temperature)
        penalty = self.penalty(metrics)
        reward = sum(weights[name] * components[name] for name in _TASKS) - penalty
        return RewardResult(float(reward), components, weights, gaps, penalty)

    def task_gaps(self, values: Mapping[str, float]) -> dict[str, float]:
        """Return bounded, dimensionless shortfalls from the task requirements."""
        detection = _probability(values["detection"], "detection_probability")
        localization = _rmse(values["localization"])
        spoofing = _probability(values["spoofing"], "spoofing_probability")
        raw = {
            "detection": max(0.0, self.requirements["detection"] - detection) / max(self.requirements["detection"], 1e-12),
            "localization": np.inf if np.isposinf(localization) else max(0.0, localization - self.requirements["localization"]) / self.requirements["localization"],
            "spoofing": max(0.0, spoofing - self.requirements["spoofing"]) / max(self.requirements["spoofing"], 1e-12),
        }
        return {name: float(min(value, self.max_gap)) for name, value in raw.items()}


def _softmax_weights(gaps: Mapping[str, float], temperature: float) -> dict[str, float]:
    logits = np.array([gaps[name] / temperature for name in _TASKS], dtype=float)
    logits -= logits.max()
    probabilities = np.exp(logits); probabilities /= probabilities.sum()
    return {name: float(value) for name, value in zip(_TASKS, probabilities)}


def _metric(metrics: Mapping[str, Any], task: str) -> float:
    if not isinstance(metrics, Mapping):
        raise TypeError("metrics must be a mapping.")
    for name in _METRIC_ALIASES[task]:
        if name in metrics:
            value = float(metrics[name])
            if np.isnan(value) or np.isneginf(value):
                raise ValueError(f"{name} must not be NaN or negative infinity.")
            return value
    raise KeyError(f"metrics must contain one of {_METRIC_ALIASES[task]}.")


def _probability(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and in [0, 1].")
    return value


def _rmse(value: float) -> float:
    value = float(value)
    if np.isnan(value) or np.isneginf(value) or value < 0.0:
        raise ValueError("localization_rmse must be non-negative and not NaN/-inf.")
    return value


def _positive(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite number.")
    return value


def _nonnegative(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a non-negative finite number.")
    return value
