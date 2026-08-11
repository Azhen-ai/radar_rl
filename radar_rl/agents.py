"""智能体定义。"""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np

from .geometry import enu_to_lla
from .models import RadarAction, RadarObservation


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
    """后续 PPO/SAC Agent 的统一接口。"""

    def act(self, observation: RadarObservation | np.ndarray) -> RadarAction:
        raise NotImplementedError

    def update(self, batch):
        raise NotImplementedError
