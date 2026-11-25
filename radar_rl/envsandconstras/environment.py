"""强化学习环境。

核心职责：
1. reset()
2. step(action)
3. 状态转移
4. 调用约束检查
5. 调用雷达探测/定位模型
6. 计算 reward
7. 判断 episode 是否结束
"""

from collections.abc import Mapping, Sequence
from typing import Any, Dict, Optional

import numpy as np

from .constraints import evaluate_constraints
from .geometry import enu_to_lla, lla_to_enu
from ..dataclasss import (
    ConstraintEvaluationInput,
    DetectionConfig,
    JointRadarState,
    LocalizationConfig,
    RadarAction,
    RadarObservation,
    RadarState,
    SpoofingConfig,
)
from ..radar.detection import (
    compute_combined_detection_probability,
    compute_detection_probability,
    compute_snr,
)
from ..radar.localization import compute_localization_rmse
from ..radar.spoofing import compute_spoofing_probability
from ..radar.directions import (
    compute_detection_directions,
    compute_localization_directions,
    compute_spoofing_directions,
)
from ..reward import FixedWeightReward, RewardResult, TaskAdaptiveReward


class RadarEnvironment:
    def __init__(self, config=None):
        self.config = config
        self.state = None
        self.reference_lla: Optional[np.ndarray] = None
        self.initial_detector_positions_enu: Optional[np.ndarray] = None
        self._previous_threat_margins_m: Optional[np.ndarray] = None
        self.rng = np.random.default_rng()

    def reset(self, *, seed: Optional[int] = None, joint: bool = False):
        """Start an episode with fixed radars and one randomly placed target.

        Radar and target positions are stored externally as LLA, while target
        sampling is performed in local ENU metres.  The target is sampled
        uniformly over the area of ``target_spawn_radius``; its subsequent
        motion is intentionally left static for the initial rollout version.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        environment_config = self._environment_config()
        self.reference_lla = self._position_option(
            environment_config, "reference_lla", (116.0, 39.9, 0.0)
        )
        self.initial_detector_positions_enu = self._position_matrix_option(
            environment_config,
            "initial_detector_positions_enu",
            ((-10_000.0, 0.0, 1_000.0), (10_000.0, 0.0, 1_000.0), (0.0, 10_000.0, 1_000.0)),
        )

        configured_detector_count = self._task_option("num_detectors", len(self.initial_detector_positions_enu))
        if int(configured_detector_count) != len(self.initial_detector_positions_enu):
            raise ValueError("task.num_detectors must match initial_detector_positions_enu.")

        target_center_enu = self._position_option(
            environment_config, "target_spawn_center_enu", (0.0, 0.0, 0.0)
        )
        spawn_radius = float(environment_config.get("target_spawn_radius", 50_000.0))
        if not np.isfinite(spawn_radius) or spawn_radius < 0.0:
            raise ValueError("environment.target_spawn_radius must be a non-negative finite number.")

        # sqrt(U) produces a target uniformly distributed over the circle's area.
        angle = self.rng.uniform(0.0, 2.0 * np.pi)
        radius = spawn_radius * np.sqrt(self.rng.uniform())
        target_enu = target_center_enu.copy()
        target_enu[:2] += radius * np.array((np.cos(angle), np.sin(angle)))
        if "target_altitude" in environment_config:
            target_enu[2] = float(environment_config["target_altitude"])
        if not np.isfinite(target_enu[2]):
            raise ValueError("environment.target_altitude must be finite.")

        detector_positions_lla = enu_to_lla(self.initial_detector_positions_enu, self.reference_lla)
        target_position_lla = enu_to_lla(target_enu, self.reference_lla)
        self.state = RadarState(
            detector_positions=detector_positions_lla,
            target_positions=np.asarray(target_position_lla, dtype=float)[None, :],
            step_index=0,
        )
        self._previous_threat_margins_m = self._threat_margins_m(
            self.initial_detector_positions_enu, target_enu
        )
        return self.joint_state() if joint else self._observations()

    def step(self, action, *, joint: bool = False):
        """Apply one action per radar and advance the environment by one step.

        ``action`` is a sequence of :class:`RadarAction` objects in detector-ID
        order (or a single action in a one-detector environment).  Requested
        destinations beyond a detector's ``speed * dt`` range are clipped to
        the reachable boundary.  Threat-zone and inter-detector-spacing
        violations terminate the episode and are reflected in the reward.

        Returns:
            observation
            reward
            terminated
            truncated
            info
        """
        if self.state is None or self.reference_lla is None or self.initial_detector_positions_enu is None:
            raise RuntimeError("reset() must be called before step().")

        actions = self._actions_in_detector_order(action)
        current_positions_enu = lla_to_enu(self.state.detector_positions, self.reference_lla)
        requested_positions_enu = lla_to_enu(
            np.stack([single_action.destination for single_action in actions]), self.reference_lla
        )
        speeds = self._detector_speeds(len(actions))
        dt = float(self._task_option("dt", 1.0))
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("task.dt must be a positive finite number.")

        displacement = requested_positions_enu - current_positions_enu
        distance = np.linalg.norm(displacement, axis=1)
        max_step_distance = speeds * dt
        scale = np.ones(len(actions), dtype=float)
        # LLA↔ENU round trips introduce sub-millimetre floating-point noise;
        # do not report a planned max-length JointPPO action as clipped solely
        # because of that conversion noise.
        over_limit = distance > max_step_distance + 1e-6
        scale[over_limit] = max_step_distance[over_limit] / distance[over_limit]
        planned_positions_enu = current_positions_enu + displacement * scale[:, None]
        # The first version plans only in the EN plane; radar altitude is fixed.
        planned_positions_enu[:, 2] = current_positions_enu[:, 2]
        self._previous_threat_margins_m = self._threat_margins_m(
            current_positions_enu,
            lla_to_enu(self.state.target_positions[0], self.reference_lla),
        )

        self.state = RadarState(
            detector_positions=enu_to_lla(planned_positions_enu, self.reference_lla),
            target_positions=self.state.target_positions.copy(),
            step_index=self.state.step_index + 1,
        )
        metrics = self.evaluate_configuration()
        reward_result = self.reward_result(metrics)
        base_reward = reward_result.reward if reward_result is not None else self.compute_reward(metrics)
        constraints = metrics["constraints"]
        terminated = not all(constraints.values())
        truncated = self.state.step_index >= int(self._task_option("max_steps", 100))
        terminal_penalty = self._terminal_penalty() if terminated else 0.0
        reward = base_reward - terminal_penalty
        violated_constraints = [name for name, satisfied in constraints.items() if not satisfied]
        info: Dict[str, Any] = {
            "metrics": metrics,
            "constraints": constraints,
            "violated_constraints": violated_constraints,
            "constraint_violations": len(violated_constraints),
            "action_clipped": bool(np.any(over_limit)),
            "base_reward": float(base_reward),
            "terminal_penalty": terminal_penalty,
        }
        if reward_result is not None:
            info["reward_diagnostics"] = {
                "components": reward_result.components,
                "weights": reward_result.weights,
                "gaps": reward_result.gaps,
                "constraint_penalty": reward_result.constraint_penalty,
            }
        observation = self.joint_state() if joint else self._observations()
        return observation, reward, terminated, truncated, info

    def evaluate_configuration(self):
        """Calculate cooperative Pd, 2-D TDOA RMSE, and hard constraints."""
        if self.state is None or self.reference_lla is None or self.initial_detector_positions_enu is None:
            raise RuntimeError("reset() must be called before evaluating a configuration.")
        detector_positions_enu = lla_to_enu(self.state.detector_positions, self.reference_lla)
        target_position_enu = lla_to_enu(self.state.target_positions[0], self.reference_lla)
        threat_margins_m = self._threat_margins_m(detector_positions_enu, target_position_enu)
        previous_margins = threat_margins_m if self._previous_threat_margins_m is None else self._previous_threat_margins_m
        dt = float(self._task_option("dt", 1.0))
        constraint_input = ConstraintEvaluationInput(
            initial_detector_positions=self.initial_detector_positions_enu,
            planned_detector_positions=detector_positions_enu,
            target_position=target_position_enu,
            max_speeds=self._detector_speeds(len(detector_positions_enu)),
            time_horizon=self.state.step_index * dt,
            threat_radius=float(self._environment_config().get("threat_radius", 5_000.0)),
            min_detector_spacing=float(self._environment_config().get("min_detector_spacing", 1_000.0)),
        )
        detection_config = DetectionConfig(**self._radar_section("detection", self._default_detection_config()))
        localization_config = LocalizationConfig(
            **self._radar_section("localization", self._default_localization_config())
        )
        spoofing_config = SpoofingConfig(**self._radar_section("spoofing", self._default_spoofing_config()))
        snr_per_detector = compute_snr(detector_positions_enu, target_position_enu, detection_config)
        detection_probabilities = compute_detection_probability(
            snr_per_detector, detection_config.false_alarm_probability
        )
        combined_detection_probability = compute_combined_detection_probability(detection_probabilities)
        localization_rmse = compute_localization_rmse(
            detector_positions_enu,
            target_position_enu,
            snr_per_detector,
            localization_config,
        )
        spoofing_probability = compute_spoofing_probability(
            detector_positions_enu, target_position_enu, spoofing_config
        )
        physical_directions = np.stack((
            compute_detection_directions(detector_positions_enu, target_position_enu, detection_config),
            compute_localization_directions(
                detector_positions_enu, target_position_enu, detection_config, localization_config
            ),
            compute_spoofing_directions(detector_positions_enu, target_position_enu, spoofing_config),
        ), axis=1)[:, :, :2]
        return {
            "detection_probability": combined_detection_probability,
            "localization_rmse": localization_rmse,
            "constraints": evaluate_constraints(constraint_input).as_dict(),
            "snr_per_detector": snr_per_detector,
            "detection_probabilities": detection_probabilities,
            "spoofing_probability": spoofing_probability,
            "physical_directions": physical_directions,
        }

    def joint_state(self) -> JointRadarState:
        """Build the physics-guided state consumed by ``JointPPOAgent``.

        This is deliberately separate from the per-radar observation API so
        existing single-agent rollouts remain compatible.  Calling
        ``reset(joint=True)`` and ``step(actions, joint=True)`` uses this
        representation directly.
        """
        if self.state is None or self.reference_lla is None:
            raise RuntimeError("reset() must be called before requesting joint_state().")
        if len(self.state.detector_positions) < 3:
            raise ValueError("physics-guided JointPPO requires at least three detectors for 2-D TDOA.")
        metrics = self.evaluate_configuration()
        detector_positions_enu = lla_to_enu(self.state.detector_positions, self.reference_lla)
        target_position_enu = lla_to_enu(self.state.target_positions[0], self.reference_lla)
        threat_margins_m = self._threat_margins_m(detector_positions_enu, target_position_enu)
        previous_margins = threat_margins_m if self._previous_threat_margins_m is None else self._previous_threat_margins_m
        rmse = float(metrics["localization_rmse"])
        rmse_score = 0.0 if np.isposinf(rmse) else 1.0 / (1.0 + rmse / self._rmse_reference())
        detection_probabilities = np.asarray(metrics["detection_probabilities"], dtype=float)
        physical_features = np.column_stack((
            np.log1p(np.asarray(metrics["snr_per_detector"], dtype=float)),
            detection_probabilities,
            np.full(len(detector_positions_enu), metrics["detection_probability"]),
            np.full(len(detector_positions_enu), rmse_score),
            np.full(len(detector_positions_enu), metrics["spoofing_probability"]),
            threat_margins_m / max(float(self._environment_config().get("threat_radius", 5_000.0)), 1.0),
            (threat_margins_m - previous_margins) / np.maximum(self._detector_speeds(len(detector_positions_enu)) * float(self._task_option("dt", 1.0)), 1e-6),
        ))
        task_context = self._task_context_features(metrics)
        if task_context is not None and self._task_context_actor_enabled():
            # The context is global at one decision instant, but duplicating it
            # for each token lets the decentralised Actor condition every
            # autoregressive detector decision on the same active priorities.
            physical_features = np.concatenate((
                physical_features,
                np.broadcast_to(task_context, (len(detector_positions_enu), len(task_context))),
            ), axis=1)
        observations = np.column_stack((
            detector_positions_enu[:, :2],
            np.broadcast_to(target_position_enu[:2], (len(detector_positions_enu), 2)),
            np.full(len(detector_positions_enu), self.state.step_index),
        ))
        global_state = np.concatenate((
            detector_positions_enu[:, :2].ravel(), target_position_enu[:2],
            np.array([metrics["detection_probability"], rmse_score, metrics["spoofing_probability"]]),
            threat_margins_m / max(float(self._environment_config().get("threat_radius", 5_000.0)), 1.0),
            (threat_margins_m - previous_margins) / np.maximum(self._detector_speeds(len(detector_positions_enu)) * float(self._task_option("dt", 1.0)), 1e-6),
        ))
        if task_context is not None and self._task_context_critic_enabled():
            # Centralised critics receive the same compact context directly,
            # in addition to the per-agent tokens above.
            global_state = np.concatenate((global_state, task_context))
        if self._joint_ppo_option("input_layout", "full_v1") == "compact_relative_v1":
            # The full representation repeats target coordinates, time and
            # global task metrics in every radar token, and repeats most of
            # them again in ``global_state``.  This layout retains the
            # agent-specific sufficient quantities while expressing geometry
            # relative to the target (translation invariant):
            #   local token = [target - radar (2), log-SNR, local Pd,
            #                  threat margin, threat-margin rate]  (6)
            #   global      = [combined Pd, RMSE score, P_spoof, time] (4)
            # Physical directions remain a separate six-dimensional input.
            # Thus the critic/safety critic see every shared value once,
            # rather than as both local-token and global duplicates.
            observations = target_position_enu[:2] - detector_positions_enu[:, :2]
            physical_features = physical_features[:, (0, 1, 5, 6)]
            max_steps = max(int(self._task_option("max_steps", 100)), 1)
            global_state = np.array((
                metrics["detection_probability"], rmse_score,
                metrics["spoofing_probability"], self.state.step_index / max_steps,
            ), dtype=float)
        input_layout = self._joint_ppo_option("input_layout", "full_v1")
        if input_layout == "structured_v1":
            # Agent-specific positions occur once; target/time occur once in
            # shared context. Derived task features are explicitly opt-in.
            physics_observations = bool(self._joint_ppo_option("physics_observations", False))
            observations = detector_positions_enu[:, :2].copy()
            if physics_observations:
                physical_features = physical_features[:, (0, 1, 5, 6)]
                global_state = np.array([*target_position_enu[:2], float(self.state.step_index),
                                        metrics["detection_probability"], rmse_score,
                                        metrics["spoofing_probability"]], dtype=float)
            else:
                physical_features = np.empty((len(detector_positions_enu), 0))
                global_state = np.array([*target_position_enu[:2], float(self.state.step_index)], dtype=float)
            if task_context is not None:
                raise ValueError("structured_v1 does not support task-derived context; use the legacy layout.")
        scaling = self._joint_ppo_option("input_scaling", {})
        if not isinstance(scaling, Mapping):
            raise TypeError("joint_ppo.input_scaling must be a mapping.")
        if scaling.get("enabled", False):
            if input_layout not in {"full_v1", "structured_v1"}:
                raise ValueError("Fixed input scaling requires full_v1 or structured_v1.")
            position_scale = float(scaling.get("position_scale_m", 10_000.0))
            if not np.isfinite(position_scale) or position_scale <= 0:
                raise ValueError("input_scaling.position_scale_m must be positive and finite.")
            max_steps = int(self._task_option("max_steps", 100))
            if max_steps <= 0:
                raise ValueError("max_steps must be positive for input scaling.")
            # Scale network features only. All simulator/safety quantities stay
            # in physical units, including positions, action distances, margins,
            # and the finite-difference direction computation.
            if input_layout == "structured_v1":
                observations[:, :2] /= position_scale
                global_state[:2] /= position_scale
                global_state[2] /= max_steps
            else:
                observations[:, :4] /= position_scale
                observations[:, 4] /= max_steps
                global_state[:2 * len(detector_positions_enu) + 2] /= position_scale
        task_weights = self._task_attention_weights(metrics)
        dt = float(self._task_option("dt", 1.0))
        return JointRadarState(
            detector_positions=self.state.detector_positions,
            reference_lla=self.reference_lla,
            observations=observations,
            physical_directions=metrics["physical_directions"],
            physical_features=physical_features,
            action_distances_m=self._detector_speeds(len(detector_positions_enu)) * dt,
            global_state=global_state,
            task_weights=task_weights,
            step_index=self.state.step_index,
            target_position_enu=target_position_enu,
            threat_radius_m=float(self._environment_config().get("threat_radius", 5_000.0)),
            threat_margins_m=threat_margins_m,
            threat_margin_rates_mps=(threat_margins_m - previous_margins) / float(self._task_option("dt", 1.0)),
        )

    def _threat_margins_m(self, detector_positions_enu: np.ndarray, target_position_enu: np.ndarray) -> np.ndarray:
        radius = float(self._environment_config().get("threat_radius", 5_000.0))
        return np.linalg.norm(detector_positions_enu - target_position_enu, axis=1) - radius

    def _actions_in_detector_order(self, action: Any) -> list[RadarAction]:
        if isinstance(action, RadarAction):
            actions = [action]
        elif isinstance(action, Sequence):
            actions = list(action)
        else:
            raise TypeError("action must be a RadarAction or a sequence of RadarAction objects.")
        if len(actions) != len(self.state.detector_positions):
            raise ValueError("one RadarAction is required for every detector.")
        if not all(isinstance(single_action, RadarAction) for single_action in actions):
            raise TypeError("every action must be a RadarAction.")
        return actions

    def _detector_speeds(self, detector_count: int) -> np.ndarray:
        values = np.asarray(self._environment_config().get("detector_speeds", 300.0), dtype=float)
        if values.ndim == 0:
            values = np.full(detector_count, values.item(), dtype=float)
        if values.shape != (detector_count,) or not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("environment.detector_speeds must be non-negative scalar or length N array.")
        return values

    def _observations(self) -> list[RadarObservation]:
        """Return the minimal local observation needed by ``RandomAgent``."""
        if self.state is None:
            raise RuntimeError("reset() must be called before requesting observations.")
        return [
            RadarObservation(
                detector_id=detector_id,
                self_position=position,
                step_index=self.state.step_index,
            )
            for detector_id, position in enumerate(self.state.detector_positions)
        ]

    def _environment_config(self) -> Mapping[str, Any]:
        if isinstance(self.config, Mapping):
            environment_config = self.config.get("environment", {})
            if isinstance(environment_config, Mapping):
                return environment_config
        return {}

    def _radar_section(self, name: str, defaults: Mapping[str, Any]) -> Dict[str, Any]:
        values = dict(defaults)
        if isinstance(self.config, Mapping):
            radar_config = self.config.get("radar", {})
            if isinstance(radar_config, Mapping):
                configured_section = radar_config.get(name, {})
                if isinstance(configured_section, Mapping):
                    values.update(configured_section)
        return values

    @staticmethod
    def _default_detection_config() -> Dict[str, Any]:
        return {
            "peak_power_w": 1.4e6,
            "transmit_gain_dbi": 20.0,
            "receive_gain_dbi": 20.0,
            "carrier_frequency_hz": 3e9,
            "receiver_bandwidth_hz": 4e6,
            "noise_figure_db": 1.8,
            "false_alarm_probability": 1e-6,
            "system_loss_db": 0.0,
            "noise_temperature_k": 290.0,
        }

    @staticmethod
    def _default_localization_config() -> Dict[str, Any]:
        return {
            "signal_bandwidth_hz": 4e6,
            "timing_std_scale": 1.57,
            "speed_of_light_m_s": 299_792_458.0,
        }

    @staticmethod
    def _default_spoofing_config() -> Dict[str, Any]:
        return {
            "range_error_m": 70.0,
            "angle_error_rad": 0.002,
            "false_target_delay_distance_m": 300.0,
            "chi_square_alpha": 0.01,
            "chi_square_dof": 2,
        }

    def _rmse_reference(self) -> float:
        reference = float(self._reward_option("rmse_reference", 1000.0))
        if not np.isfinite(reference) or reference <= 0.0:
            raise ValueError("reward.rmse_reference must be a positive finite number.")
        return reference

    def _task_context_features(self, metrics: Mapping[str, Any]) -> np.ndarray | None:
        """Return the configured task-priority features when enabled.

        The reward evaluator is the single source of truth for task order and
        gap/weight definitions.  The full context normalises clipped gaps by
        ``max_gap``; the critic-only ablation exposes just the three already
        normalised dynamic weights.
        """
        if not self._task_context_enabled():
            return None
        result = self.reward_result(metrics)
        if result is None:
            raise ValueError("task_context requires all three task metrics and a three-task reward.")
        names = ("detection", "localization", "spoofing")
        weights = np.array([result.weights[name] for name in names], dtype=float)
        mode = self._task_context_option("features", "gaps_and_weights")
        if mode == "dynamic_weights":
            context = weights
        elif mode == "gaps_and_weights":
            max_gap = self._task_context_max_gap()
            gaps = np.array([result.gaps[name] / max_gap for name in names], dtype=float)
            context = np.concatenate((np.clip(gaps, 0.0, 1.0), weights))
        else:
            raise ValueError("task_context.features must be 'dynamic_weights' or 'gaps_and_weights'.")
        if not np.all(np.isfinite(context)):
            raise ValueError("task context features must be finite.")
        return context

    def _task_context_enabled(self) -> bool:
        return bool(self._task_context_option("enabled", False))

    def _task_context_actor_enabled(self) -> bool:
        return bool(self._task_context_option("actor", True))

    def _task_context_critic_enabled(self) -> bool:
        return bool(self._task_context_option("critic", True))

    def _task_context_option(self, name: str, default: Any) -> Any:
        if not isinstance(self.config, Mapping):
            return default
        context = self.config.get("task_context", {})
        if not isinstance(context, Mapping):
            raise TypeError("task_context must be a mapping.")
        return context.get(name, default)

    def _joint_ppo_option(self, name: str, default: Any) -> Any:
        """Return a JointPPO option without coupling the environment to a trainer."""
        if not isinstance(self.config, Mapping):
            return default
        training = self.config.get("training", {})
        if not isinstance(training, Mapping):
            return default
        joint_ppo = training.get("joint_ppo", {})
        return joint_ppo.get(name, default) if isinstance(joint_ppo, Mapping) else default

    def _task_context_max_gap(self) -> float:
        adaptive = self._reward_option("task_adaptive", {})
        if not isinstance(adaptive, Mapping):
            raise TypeError("reward.task_adaptive must be a mapping.")
        max_gap = float(adaptive.get("max_gap", 10.0))
        if not np.isfinite(max_gap) or max_gap <= 0.0:
            raise ValueError("reward.task_adaptive.max_gap must be positive and finite for task_context.")
        return max_gap

    def _task_attention_weights(self, metrics: Mapping[str, Any]) -> np.ndarray | None:
        """Return the current reward weights as normalized task tokens for Actor attention.

        In AW-JPPO these are state-dependent dynamic weights; in FW+CA they
        are the fixed objective weights.  Both are kept outside Actor
        observations and stored with each on-policy transition.
        """
        if not isinstance(self.config, Mapping):
            return None
        attention = self.config.get("task_cross_attention", {})
        if not isinstance(attention, Mapping):
            raise TypeError("task_cross_attention must be a mapping.")
        if not bool(attention.get("enabled", False)):
            return None
        result = self.reward_result(metrics)
        if result is None:
            raise ValueError("task_cross_attention requires a three-task reward.")
        return np.array([result.weights[name] for name in ("detection", "localization", "spoofing")], dtype=float)

    def _task_option(self, name: str, default: Any) -> Any:
        if isinstance(self.config, Mapping):
            task_config = self.config.get("task", {})
            if isinstance(task_config, Mapping):
                return task_config.get(name, default)
        return default

    @staticmethod
    def _position_option(config: Mapping[str, Any], name: str, default: Any) -> np.ndarray:
        position = np.asarray(config.get(name, default), dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError(f"environment.{name} must be a finite position with shape (3,).")
        return position

    @staticmethod
    def _position_matrix_option(config: Mapping[str, Any], name: str, default: Any) -> np.ndarray:
        positions = np.asarray(config.get(name, default), dtype=float)
        if positions.ndim != 2 or positions.shape[1] != 3 or len(positions) == 0:
            raise ValueError(f"environment.{name} must have non-empty shape (N, 3).")
        if not np.all(np.isfinite(positions)):
            raise ValueError(f"environment.{name} must contain only finite values.")
        return positions

    def compute_reward(self, metrics: Mapping[str, Any]) -> float:
        """Return the planning reward specified by section 2 of the proposal.

        When spoofing probability is supplied, detection, localisation and
        anti-spoofing utilities are combined with configurable fixed weights.
        The anti-spoofing utility is ``1 - P_spoof``.  The legacy two-objective
        formula remains available for callers that do not supply spoofing.

        ``metrics`` must provide ``detection_probability`` (or ``pd``) and
        ``localization_rmse`` (or ``rmse``). Constraint results are optional.
        A false value in the ``constraints`` mapping, or a positive
        ``constraint_violations`` count, subtracts the configured
        ``reward.constraint_penalty`` once per violated constraint.
        """
        if not isinstance(metrics, Mapping):
            raise TypeError("metrics must be a mapping of configuration metrics.")

        pd = self._metric(metrics, "detection_probability", "pd")
        rmse = self._metric(metrics, "localization_rmse", "rmse", allow_positive_infinity=True)
        if not 0.0 <= pd <= 1.0:
            raise ValueError("detection_probability must be in [0, 1].")
        if rmse < 0.0:
            raise ValueError("localization_rmse must be non-negative.")

        rmse_reference = float(self._reward_option("rmse_reference", 1000.0))
        if not np.isfinite(rmse_reference) or rmse_reference <= 0.0:
            raise ValueError("reward.rmse_reference must be a positive finite number.")
        penalty = float(self._reward_option("constraint_penalty", 0.0))
        if not np.isfinite(penalty) or penalty < 0.0:
            raise ValueError("reward.constraint_penalty must be a non-negative finite number.")
        reward_result = self.reward_result(metrics)
        if reward_result is not None:
            return reward_result.reward

        # Legacy two-objective path for callers without spoofing metrics.
        reward = 0.0 if np.isposinf(rmse) else pd / (1.0 + rmse / rmse_reference)
        return float(reward - penalty * self._constraint_violation_count(metrics))

    def reward_result(self, metrics: Mapping[str, Any]) -> RewardResult | None:
        """Return full three-task reward diagnostics when spoofing is available.

        The legacy two-task callers retain their historical scalar reward
        path.  JointPPO environments always provide all three metrics.
        """
        if not any(name in metrics for name in ("spoofing_probability", "p_spoof", "spoofing")):
            return None
        rmse_reference = float(self._reward_option("rmse_reference", 1000.0))
        penalty = float(self._reward_option("constraint_penalty", 0.0))
        return self._reward_function(rmse_reference=rmse_reference, constraint_penalty=penalty).evaluate(metrics)

    def _reward_function(self, *, rmse_reference: float, constraint_penalty: float):
        mode = self._reward_option("mode", "fixed")
        if mode == "fixed":
            weights = self._reward_option(
                "objective_weights", {"detection": 0.4, "localization": 0.3, "spoofing": 0.3}
            )
            if not isinstance(weights, Mapping):
                raise TypeError("reward.objective_weights must be a mapping.")
            return FixedWeightReward(weights, rmse_reference=rmse_reference, constraint_penalty=constraint_penalty)
        if mode == "task_adaptive":
            adaptive = self._reward_option("task_adaptive", {})
            if not isinstance(adaptive, Mapping):
                raise TypeError("reward.task_adaptive must be a mapping.")
            requirements = adaptive.get("requirements")
            if not isinstance(requirements, Mapping):
                raise TypeError("reward.task_adaptive.requirements must be a mapping.")
            return TaskAdaptiveReward(
                requirements,
                rmse_reference=rmse_reference,
                temperature=float(adaptive.get("temperature", 1.0)),
                max_gap=float(adaptive.get("max_gap", 10.0)),
                constraint_penalty=constraint_penalty,
            )
        raise ValueError("reward.mode must be 'fixed' or 'task_adaptive'.")

    def _terminal_penalty(self) -> float:
        penalty = float(self._reward_option("terminal_penalty", 0.0))
        if not np.isfinite(penalty) or penalty < 0.0:
            raise ValueError("reward.terminal_penalty must be a non-negative finite number.")
        return penalty

    @staticmethod
    def _metric(
        metrics: Mapping[str, Any], *names: str, allow_positive_infinity: bool = False
    ) -> float:
        for name in names:
            if name in metrics:
                value = float(metrics[name])
                if np.isnan(value) or np.isneginf(value) or (np.isposinf(value) and not allow_positive_infinity):
                    raise ValueError(f"{name} must be finite.")
                return value
        expected = " or ".join(repr(name) for name in names)
        raise KeyError(f"metrics must contain {expected}.")

    def _reward_option(self, name: str, default: Any) -> Any:
        if isinstance(self.config, Mapping):
            reward_config = self.config.get("reward", {})
            if isinstance(reward_config, Mapping):
                return reward_config.get(name, default)
        return default

    @staticmethod
    def _constraint_violation_count(metrics: Mapping[str, Any]) -> int:
        if "constraint_violations" in metrics:
            count = int(metrics["constraint_violations"])
            if count < 0:
                raise ValueError("constraint_violations must be non-negative.")
            return count

        constraints = metrics.get("constraints", {})
        if constraints is None:
            return 0
        if isinstance(constraints, Mapping):
            return sum(not bool(is_satisfied) for is_satisfied in constraints.values())
        if isinstance(constraints, (bool, np.bool_)):
            return int(not constraints)
        raise TypeError("constraints must be a bool or a mapping of bool values.")
   
