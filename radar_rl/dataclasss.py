"""数据模型。

建议在这里定义：
- Detector / DetectorConfig
- Target / TargetConfig
- RadarState
- RadarAction
- TaskConfig
- RewardConfig
- TrainingConfig
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional
import numpy as np


@dataclass
class Detector:
    detector_id: int
    position: np.ndarray
    speed: float = 0.0


@dataclass
class Target:
    target_id: int
    position: np.ndarray
    threat_radius: float = 0.0


@dataclass
class RadarState:
    """环境状态；所有位置均为 ``[lon_deg, lat_deg, alt_m]``。"""
    detector_positions: np.ndarray
    target_positions: np.ndarray
    step_index: int = 0


@dataclass
class RadarObservation:
    """单个雷达 agent 的局部观测。

    所有位置均为 ``[lon_deg, lat_deg, alt_m]``。环境内部可持有完整的
    :class:`RadarState`，但每个 agent 只应接收自己的 ``RadarObservation``。

    ``visible_target_positions`` 是本雷达在本时刻实际探测到的目标位置；没有
    探测到目标时为形状 ``(0, 3)`` 的数组。``neighbor_positions`` 仅包含通信或
    本地传感器允许获得的其他雷达位置，不能默认填入全部探测器的真实位置。
    ``measurements`` 可承载量测噪声、方位角、距离、SNR 等雷达模型的附加信息。
    """

    detector_id: int
    self_position: np.ndarray
    visible_target_positions: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    visible_target_ids: Optional[np.ndarray] = None
    neighbor_positions: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    step_index: int = 0
    measurements: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.detector_id < 0:
            raise ValueError("detector_id must be non-negative.")
        self.self_position = np.asarray(self.self_position, dtype=float)
        if self.self_position.shape != (3,):
            raise ValueError("RadarObservation.self_position must have shape (3,).")
        for name in ("visible_target_positions", "neighbor_positions"):
            positions = np.asarray(getattr(self, name), dtype=float)
            if positions.ndim != 2 or positions.shape[1] != 3:
                raise ValueError(f"RadarObservation.{name} must have shape (N, 3).")
            setattr(self, name, positions)
        if self.visible_target_ids is not None:
            self.visible_target_ids = np.asarray(self.visible_target_ids)
            if self.visible_target_ids.shape != (len(self.visible_target_positions),):
                raise ValueError("visible_target_ids must contain one ID per visible target.")


@dataclass
class RadarAction:
    """一台探测器的动作：下一时刻目标位置（对外接口为 LLA）。

    ``destination`` 为 ``[longitude_deg, latitude_deg, altitude_m]``。
    多探测器协同场景中，环境应收集每个 agent 返回的一个 ``RadarAction``。
    """
    destination: np.ndarray
    reference_lla: Optional[np.ndarray] = None
    local_destination: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.destination = np.asarray(self.destination, dtype=float)
        if self.destination.shape != (3,):
            raise ValueError("RadarAction.destination must have shape (3,).")
        if abs(self.destination[1]) > 90.0:
            raise ValueError("RadarAction latitude must be in [-90, 90] degrees.")
        if self.reference_lla is not None:
            self.reference_lla = np.asarray(self.reference_lla, dtype=float)
            if self.reference_lla.shape != (3,):
                raise ValueError("RadarAction.reference_lla must have shape (3,).")
        if self.local_destination is not None:
            self.local_destination = np.asarray(self.local_destination, dtype=float)
            if self.local_destination.shape != (3,):
                raise ValueError("RadarAction.local_destination must have shape (3,).")

    @property
    def values(self) -> np.ndarray:
        """Backward-compatible alias for the externally visible LLA destination."""
        return self.destination


@dataclass
class JointRadarState:
    """联合策略在一个决策时刻需要的数值化状态。

    位置对外保持 LLA；``physical_directions`` 和 ``physical_features``
    则位于以 ``reference_lla`` 为原点的局部 ENU 坐标系。第一版固定在
    水平面规划，因此每个物理方向为 ``[east, north]``，依次对应探测、
    定位和抗欺骗三个优化目标。``physical_features`` 保存计算这些方向
    时使用或可供策略使用的物理量（如 SNR、Pd、RMSE、欺骗概率）；其
    特征维度由具体任务决定。
    """

    detector_positions: np.ndarray
    reference_lla: np.ndarray
    observations: np.ndarray
    physical_directions: np.ndarray
    physical_features: np.ndarray
    action_distances_m: float | np.ndarray
    global_state: Optional[np.ndarray] = None
    task_weights: Optional[np.ndarray] = None
    step_index: int = 0
    target_position_enu: Optional[np.ndarray] = None
    threat_radius_m: Optional[float] = None
    threat_margins_m: Optional[np.ndarray] = None
    threat_margin_rates_mps: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.detector_positions = _as_position_matrix(self.detector_positions, "detector_positions")
        agent_count = len(self.detector_positions)
        self.reference_lla = np.asarray(self.reference_lla, dtype=float)
        if self.reference_lla.shape != (3,) or not np.all(np.isfinite(self.reference_lla)):
            raise ValueError("reference_lla must be a finite position with shape (3,).")

        self.observations = _as_agent_feature_matrix(self.observations, agent_count, "observations")
        self.physical_features = _as_agent_feature_matrix(
            self.physical_features, agent_count, "physical_features"
        )
        self.physical_directions = np.asarray(self.physical_directions, dtype=float)
        if self.physical_directions.shape != (agent_count, 3, 2) or not np.all(
            np.isfinite(self.physical_directions)
        ):
            raise ValueError(
                "physical_directions must be finite with shape (num_agents, 3, 2)."
            )

        distances = np.asarray(self.action_distances_m, dtype=float)
        if distances.ndim == 0:
            distances = np.full(agent_count, distances.item(), dtype=float)
        if distances.shape != (agent_count,) or not np.all(np.isfinite(distances)) or np.any(distances < 0.0):
            raise ValueError("action_distances_m must be a non-negative finite scalar or one value per agent.")
        self.action_distances_m = distances

        if self.target_position_enu is not None:
            self.target_position_enu = np.asarray(self.target_position_enu, dtype=float)
            if self.target_position_enu.shape != (3,) or not np.all(np.isfinite(self.target_position_enu)):
                raise ValueError("target_position_enu must be a finite position with shape (3,).")
        if self.threat_radius_m is not None:
            self.threat_radius_m = float(self.threat_radius_m)
            if not np.isfinite(self.threat_radius_m) or self.threat_radius_m < 0.0:
                raise ValueError("threat_radius_m must be non-negative and finite.")
        for name in ("threat_margins_m", "threat_margin_rates_mps"):
            value = getattr(self, name)
            if value is not None:
                value = np.asarray(value, dtype=float)
                if value.shape != (agent_count,) or not np.all(np.isfinite(value)):
                    raise ValueError(f"{name} must be a finite vector with one entry per agent.")
                setattr(self, name, value)

        if self.global_state is not None:
            self.global_state = np.asarray(self.global_state, dtype=float)
            if self.global_state.ndim != 1 or not np.all(np.isfinite(self.global_state)):
                raise ValueError("global_state must be a finite one-dimensional array.")
        if self.task_weights is not None:
            self.task_weights = np.asarray(self.task_weights, dtype=float)
            if self.task_weights.shape != (3,) or not np.all(np.isfinite(self.task_weights)) or np.any(self.task_weights < 0.0):
                raise ValueError("task_weights must be a finite non-negative vector of shape (3,).")
            if not np.isclose(self.task_weights.sum(), 1.0, atol=1e-6):
                raise ValueError("task_weights must sum to one.")
        if not isinstance(self.step_index, (int, np.integer)) or self.step_index < 0:
            raise ValueError("step_index must be a non-negative integer.")

    @property
    def policy_observations(self) -> np.ndarray:
        """Actor 输入：局部观测和每台雷达对应的物理特征。"""
        return np.concatenate((self.observations, self.physical_features), axis=1)


def _as_agent_feature_matrix(values: np.ndarray, agent_count: int, name: str) -> np.ndarray:
    features = np.asarray(values, dtype=float)
    if features.ndim != 2 or features.shape[0] != agent_count or not np.all(np.isfinite(features)):
        raise ValueError(f"{name} must be a finite matrix with one row per agent.")
    return features


@dataclass
class TaskConfig:
    num_detectors: int = 3
    max_steps: int = 100
    dt: float = 1.0


@dataclass
class DetectionConfig:
    """Physical parameters for passive single-pulse detection.

    Gains, noise figure, and system loss are specified in dB/dBi at the
    interface and converted to linear values by ``radar.detection``.
    """

    peak_power_w: float
    transmit_gain_dbi: float
    receive_gain_dbi: float | np.ndarray
    carrier_frequency_hz: float
    receiver_bandwidth_hz: float
    noise_figure_db: float
    false_alarm_probability: float
    system_loss_db: float = 0.0
    noise_temperature_k: float = 290.0


@dataclass
class LocalizationConfig:
    """Parameters for fixed-altitude 2-D TDOA localisation."""

    signal_bandwidth_hz: float
    timing_std_scale: float = 1.57
    speed_of_light_m_s: float = 299_792_458.0


@dataclass
class SpoofingConfig:
    """Parameters of the range-delay false-target consistency model.

    ``range_error_m`` and ``angle_error_rad`` may be scalars shared by all
    radars or one value per radar.  The chi-square gate follows the MATLAB
    reference model in ``参考文件/Pf_theoretics.m``.
    """

    range_error_m: float | np.ndarray
    angle_error_rad: float | np.ndarray
    false_target_delay_distance_m: float
    chi_square_alpha: float = 0.01
    chi_square_dof: int = 2


@dataclass
class ConstraintEvaluationInput:
    """Inputs for evaluating the deployment constraints in local ENU metres."""

    initial_detector_positions: np.ndarray
    planned_detector_positions: np.ndarray
    target_position: np.ndarray
    max_speeds: float | np.ndarray
    time_horizon: float
    threat_radius: float
    min_detector_spacing: float

    def __post_init__(self) -> None:
        self.initial_detector_positions = _as_position_matrix(
            self.initial_detector_positions, "initial_detector_positions"
        )
        self.planned_detector_positions = _as_position_matrix(
            self.planned_detector_positions, "planned_detector_positions"
        )
        if self.initial_detector_positions.shape != self.planned_detector_positions.shape:
            raise ValueError(
                "initial_detector_positions and planned_detector_positions must have the same shape."
            )
        self.target_position = np.asarray(self.target_position, dtype=float)
        if self.target_position.shape != (3,) or not np.all(np.isfinite(self.target_position)):
            raise ValueError("target_position must be a finite position with shape (3,).")

        speeds = np.asarray(self.max_speeds, dtype=float)
        detector_count = len(self.initial_detector_positions)
        if speeds.ndim == 0:
            speeds = np.full(detector_count, speeds.item(), dtype=float)
        if speeds.shape != (detector_count,) or not np.all(np.isfinite(speeds)):
            raise ValueError("max_speeds must be finite scalar or have one value per detector.")
        if np.any(speeds < 0.0):
            raise ValueError("max_speeds must be non-negative.")
        self.max_speeds = speeds

        for name in ("time_horizon", "threat_radius", "min_detector_spacing"):
            value = float(getattr(self, name))
            if not np.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be a non-negative finite number.")
            setattr(self, name, value)


@dataclass(frozen=True)
class ConstraintEvaluation:
    """Boolean results of the three hard deployment constraints."""

    reachable: bool
    outside_threat_zone: bool
    minimum_spacing: bool

    @property
    def feasible(self) -> bool:
        return self.reachable and self.outside_threat_zone and self.minimum_spacing

    def as_dict(self) -> Dict[str, bool]:
        """Return the mapping expected by ``RadarEnvironment.compute_reward``."""
        return {
            "reachable": self.reachable,
            "outside_threat_zone": self.outside_threat_zone,
            "minimum_spacing": self.minimum_spacing,
        }


def _as_position_matrix(values: np.ndarray, name: str) -> np.ndarray:
    positions = np.asarray(values, dtype=float)
    if positions.shape == (3,):
        positions = positions[None, :]
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (N, 3).")
    if not np.all(np.isfinite(positions)):
        raise ValueError(f"{name} must contain only finite values.")
    return positions
