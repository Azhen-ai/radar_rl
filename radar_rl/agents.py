"""智能体定义。"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Optional
import numpy as np

from .geometry import enu_to_lla, lla_to_enu
from .dataclasss import JointRadarState, RadarAction, RadarObservation
from .safety import ThreatZoneSafetyFilter


class BaseAgent(ABC):
    """单雷达智能体：以 LLA 输入输出、以局部 ENU 作为决策空间。"""

    def __init__(self, detector_id: Optional[int] = None, reference_lla: Optional[np.ndarray] = None) -> None:
        if detector_id is not None and detector_id < 0:
            raise ValueError("detector_id must be non-negative.")
        self.detector_id = detector_id
        self.reference_lla = None if reference_lla is None else np.asarray(reference_lla, dtype=float)
        if self.reference_lla is not None and self.reference_lla.shape != (3,):
            raise ValueError("reference_lla must have shape (3,).")

    def _position_from_observation(self, observation: RadarObservation | np.ndarray) -> np.ndarray:
        if isinstance(observation, RadarObservation):
            if self.detector_id is not None and observation.detector_id != self.detector_id:
                raise ValueError("observation belongs to a different detector_id.")
            return observation.self_position
        position = np.asarray(observation, dtype=float)
        if position.shape != (3,):
            raise ValueError("observation must be RadarObservation or one LLA position with shape (3,).")
        return position

    def _reference_for(self, position_lla: np.ndarray) -> np.ndarray:
        return self.reference_lla.copy() if self.reference_lla is not None else position_lla.copy()

    @abstractmethod
    def act(self, observation: RadarObservation | np.ndarray) -> RadarAction:
        """Return this agent's radar destination at time T in LLA."""


class RandomAgent(BaseAgent):
    """在局部 ENU 可行盒内随机采样，再转换为 LLA 位置动作。"""

    def __init__(self, detector_id: Optional[int] = None, reference_lla: Optional[np.ndarray] = None,
                 enu_lower: np.ndarray = (-10_000.0, -10_000.0, 0.0),
                 enu_upper: np.ndarray = (10_000.0, 10_000.0, 0.0), seed: Optional[int] = None) -> None:
        super().__init__(detector_id=detector_id, reference_lla=reference_lla)
        self.enu_lower, self.enu_upper = np.asarray(enu_lower, dtype=float), np.asarray(enu_upper, dtype=float)
        if (self.enu_lower.shape != (3,) or self.enu_upper.shape != (3,)
                or np.any(self.enu_lower > self.enu_upper) or np.all(self.enu_lower == self.enu_upper)):
            raise ValueError("ENU bounds must have shape (3,), lower values must not exceed upper values, and at least one dimension must vary.")
        self.rng = np.random.default_rng(seed)

    def act(self, observation: RadarObservation | np.ndarray) -> RadarAction:
        current_position = self._position_from_observation(observation)
        reference_lla = self._reference_for(current_position)
        local_destination = self.rng.uniform(self.enu_lower, self.enu_upper)
        return RadarAction(destination=enu_to_lla(local_destination, reference_lla), reference_lla=reference_lla,
                           local_destination=local_destination)


class RLAgent(BaseAgent):
    """单雷达学习算法的通用占位接口。"""

    def act(self, observation: RadarObservation | np.ndarray) -> RadarAction:
        raise NotImplementedError

    def update(self, batch: Any, **kwargs: Any):
        raise NotImplementedError


@dataclass(frozen=True)
class JointPolicyStep:
    """一次联合决策的训练信息，供 rollout 写入 ``JointRolloutBuffer``。"""

    weights: np.ndarray
    residual_logits: np.ndarray
    residual: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    value: float
    residual_std: Optional[np.ndarray] = None
    dirichlet_concentration: Optional[np.ndarray] = None
    safe_actions: Optional[np.ndarray] = None
    intervention: bool = False
    correction_m: float = 0.0


class JointRLAgent(ABC):
    """联合多雷达策略的通用接口。

    ``act`` 始终一次生成并返回所有雷达的动作。动作列表的顺序与
    ``JointRadarState.detector_positions`` 的行顺序一致；第一版约定该
    顺序就是固定的 detector ID 顺序。
    """

    @abstractmethod
    def act(self, state: JointRadarState, *, deterministic: bool = False) -> list[RadarAction]:
        """Return one LLA destination per radar."""

    @abstractmethod
    def update(self, batch: Any, **kwargs: Any):
        """Update the underlying learning algorithm from a rollout batch."""


class JointPPOAgent(JointRLAgent):
    """将 JointPPO 的自回归权重策略适配为环境可执行的二维位置动作。

    ``policy`` 必须提供 ``act(observations, physical_directions,
    global_state, deterministic=...)`` 和 ``update(batch, **kwargs)``，与
    :class:`radar_rl.algorithms.JointPPO.JointPPO` 的接口一致。环境仍是
    速度、威胁区和间距约束的最终裁决者；本类仅根据状态给出的期望步长
    沿融合后的物理方向生成目的地。策略动作的前 3 维为物理权重，后 2
    维是已被策略 ``tanh`` 限制在 ``[-1, 1]``、再乘以
    ``residual_scale`` 的二维 residual，最后一维为 ``[-1, 1]`` 的步长
    fraction logit（映射到 ``[0, 1]``）。

    Direct mode uses three coordinates (raw East/North and movement logit).
    Direct-heading mode uses two (heading/pi and movement logit). The latter
    has no radial direction coordinate. Legacy diagnostic names such as
    residual_logits store the directional policy coordinates in direct modes.
    """

    def __init__(self, policy: Any, *, residual_scale: float = 0.1, safety_filter: ThreatZoneSafetyFilter | None = None) -> None:
        if not callable(getattr(policy, "act", None)) or not callable(getattr(policy, "update", None)):
            raise TypeError("policy must provide callable act() and update() methods.")
        if not np.isfinite(residual_scale) or not 0.0 <= residual_scale <= 1.0:
            raise ValueError("residual_scale must be a finite value in [0, 1].")
        self.policy = policy
        self.residual_scale = float(residual_scale)
        self.safety_filter = safety_filter
        self.last_policy_step: Optional[JointPolicyStep] = None
        self.direct_action = bool(getattr(getattr(policy, "actor", None), "direct_action", False))
        self.heading_action = bool(getattr(getattr(policy, "actor", None), "heading_action", False))

    def act(self, state: JointRadarState, *, deterministic: bool = False) -> list[RadarAction]:
        actions, policy_step = self.act_with_details(state, deterministic=deterministic)
        self.last_policy_step = policy_step
        return actions

    def act_with_details(
        self, state: JointRadarState, *, deterministic: bool = False,
        movement_fraction_override: float | None = None,
        zero_directional_residual: bool = False,
    ) -> tuple[list[RadarAction], JointPolicyStep]:
        """Generate actions and retain PPO quantities needed for one transition.

        The override arguments are evaluation-only counterfactual controls.
        They change executed action components after policy inference;
        training callers must keep their defaults.
        """
        if not isinstance(state, JointRadarState):
            raise TypeError("state must be a JointRadarState.")

        packed_directions = state.physical_directions.reshape(len(state.detector_positions), -1)
        task_kwargs = {} if state.task_weights is None else {"task_weights": state.task_weights}
        policy_actions, log_probs, value = self.policy.act(
            state.policy_observations,
            packed_directions,
            state.global_state,
            deterministic=deterministic,
            **task_kwargs,
        )
        policy_actions = _as_numpy(policy_actions, "actions").copy()
        log_probs = _as_numpy(log_probs, "log_probs")
        value = _scalar(value, "value")
        count = len(state.detector_positions)
        action_dim = 2 if self.heading_action else (3 if self.direct_action else 6)
        direction_dim = 1 if self.heading_action else 2
        direction_start = 0 if self.direct_action else 3
        if policy_actions.shape != (count, action_dim) or not np.all(np.isfinite(policy_actions)):
            raise ValueError(f"policy actions must have finite shape (num_agents, {action_dim}).")
        if log_probs.shape != (count,) or not np.all(np.isfinite(log_probs)):
            raise ValueError("policy log_probs must have finite shape (num_agents,).")
        if movement_fraction_override is not None:
            if not np.isfinite(movement_fraction_override) or not 0.0 <= movement_fraction_override <= 1.0:
                raise ValueError("movement_fraction_override must be finite and in [0, 1].")
            policy_actions[:, -1] = 2.0 * float(movement_fraction_override) - 1.0
        if zero_directional_residual:
            if self.direct_action:
                raise ValueError("Direct actions have no directional residual to zero.")
            policy_actions[:, 3:5] = 0.0

        weights = policy_actions[:, :direction_start]
        residual_logits = policy_actions[:, direction_start:direction_start + direction_dim]
        movement_fraction = np.clip((policy_actions[:, -1] + 1.0) / 2.0, 0.0, 1.0)
        if self.heading_action:
            angle = np.pi * residual_logits[:, 0]
            residual = np.column_stack((np.cos(angle), np.sin(angle)))
        else:
            residual = (1.0 if self.direct_action else self.residual_scale) * residual_logits
        residual_std = None
        dirichlet_concentration = None
        diagnostics = getattr(self.policy, "action_diagnostics", None)
        if callable(diagnostics):
            diagnostic_values = diagnostics(
                state.policy_observations, packed_directions, policy_actions,
                global_state=state.global_state, **task_kwargs,
            )
            if not isinstance(diagnostic_values, dict) or "residual_std" not in diagnostic_values:
                raise ValueError("policy action_diagnostics must return a residual_std entry.")
            residual_std = _as_numpy(diagnostic_values["residual_std"], "residual_std")
            # The continuous distribution also contains the movement-fraction
            # logit.  Keep the historical residual diagnostics restricted to
            # its two directional coordinates.
            if residual_std.shape != (count, direction_dim + 1) or not np.all(np.isfinite(residual_std)):
                raise ValueError("policy standard deviation has incompatible shape.")
            residual_std = residual_std[:, :direction_dim]
            if "dirichlet_concentration" in diagnostic_values:
                dirichlet_concentration = _as_numpy(diagnostic_values["dirichlet_concentration"], "dirichlet_concentration")
                if dirichlet_concentration.shape != (count, 3) or not np.all(np.isfinite(dirichlet_concentration)):
                    raise ValueError("policy dirichlet_concentration must have finite shape (num_agents, 3).")
        base_direction = np.zeros((count, 2)) if self.direct_action else np.sum(weights[:, :, None] * state.physical_directions, axis=1)
        direction = base_direction + residual
        norm = np.linalg.norm(direction, axis=1, keepdims=True)
        direction = np.divide(direction, norm, out=np.zeros_like(direction), where=norm > 1e-12)
        current_enu = lla_to_enu(state.detector_positions, state.reference_lla)
        raw_destination = current_enu.copy()
        raw_destination[:, :2] += direction * (state.action_distances_m * movement_fraction)[:, None]
        # The first JointPPO version plans only East/North; preserve altitude.
        raw_destination[:, 2] = current_enu[:, 2]
        local_destination = raw_destination
        safe_actions = policy_actions.copy()
        intervention = False
        correction_m = 0.0
        if self.safety_filter is not None:
            if state.target_position_enu is None or state.threat_radius_m is None:
                raise ValueError("safety filtering requires target_position_enu and threat_radius_m in JointRadarState.")
            filtered = self.safety_filter.filter(
                current_enu, raw_destination, state.target_position_enu, state.threat_radius_m
            )
            local_destination = filtered.destinations_enu
            intervention = bool(np.any(filtered.interventions))
            correction_m = float(np.linalg.norm(filtered.correction_m))
            if intervention:
                # The projection stays on the requested segment, so its
                # direction is already represented by the raw weights and
                # residual.  Only its travel fraction changes, exactly
                # matching the physical action executed by the environment.
                safe_distance = np.linalg.norm(local_destination[:, :2] - current_enu[:, :2], axis=1)
                safe_fraction = np.clip(safe_distance / np.maximum(state.action_distances_m, 1e-12), 0.0, 1.0)
                safe_actions[:, -1] = np.clip(2.0 * safe_fraction - 1.0, -1.0 + 1e-6, 1.0 - 1e-6)
        destinations = enu_to_lla(local_destination, state.reference_lla)
        actions = [
            RadarAction(destination=destination, reference_lla=state.reference_lla, local_destination=local)
            for destination, local in zip(destinations, local_destination)
        ]
        policy_step = JointPolicyStep(
            weights=weights, residual_logits=residual_logits, residual=residual,
            actions=policy_actions, log_probs=log_probs, value=value, residual_std=residual_std,
            dirichlet_concentration=dirichlet_concentration,
            safe_actions=safe_actions, intervention=intervention, correction_m=correction_m,
        )
        self.last_policy_step = policy_step
        return actions, policy_step

    def update(self, batch: Any, **kwargs: Any):
        """Delegate optimisation to JointPPO while retaining the common agent API."""
        return self.policy.update(batch, **kwargs)


def _as_numpy(value: Any, name: str) -> np.ndarray:
    """Convert a NumPy value or a detached Torch tensor without importing Torch."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    result = np.asarray(value, dtype=float)
    return result


def _scalar(value: Any, name: str) -> float:
    result = _as_numpy(value, name)
    if result.size != 1 or not np.isfinite(result.item()):
        raise ValueError(f"policy {name} must be one finite scalar.")
    return float(result.item())
