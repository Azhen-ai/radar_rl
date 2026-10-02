"""Minimal-intervention safety filtering for joint radar destinations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SafetyFilterResult:
    """Result of filtering one joint physical action."""

    destinations_enu: np.ndarray
    interventions: np.ndarray
    correction_m: np.ndarray


class ThreatZoneSafetyFilter:
    """Project only segments that would enter a target-centred threat sphere.

    The first intersection with ``threat_radius + margin`` is selected.  This
    is the smallest correction along the requested segment that prevents both
    endpoint violations and unobserved segment crossings.  Already-safe
    segments are returned byte-for-byte unchanged.
    """

    def __init__(self, *, margin_m: float = 1.0) -> None:
        if not np.isfinite(margin_m) or margin_m < 0.0:
            raise ValueError("margin_m must be a non-negative finite number.")
        self.margin_m = float(margin_m)

    def filter(
        self,
        current_positions_enu: np.ndarray,
        requested_destinations_enu: np.ndarray,
        target_position_enu: np.ndarray,
        threat_radius_m: float,
    ) -> SafetyFilterResult:
        current = _positions(current_positions_enu, "current_positions_enu")
        requested = _positions(requested_destinations_enu, "requested_destinations_enu")
        target = np.asarray(target_position_enu, dtype=float)
        if requested.shape != current.shape or target.shape != (3,) or not np.all(np.isfinite(target)):
            raise ValueError("incompatible or non-finite safety-filter geometry.")
        if not np.isfinite(threat_radius_m) or threat_radius_m < 0.0:
            raise ValueError("threat_radius_m must be a non-negative finite number.")

        safe_radius = float(threat_radius_m) + self.margin_m
        safe = requested.copy()
        interventions = np.zeros(len(current), dtype=bool)
        for index, (start, end) in enumerate(zip(current, requested)):
            fraction = _first_entry_fraction(start, end, target, safe_radius)
            if fraction is not None:
                safe[index] = start + fraction * (end - start)
                interventions[index] = True
        correction = np.linalg.norm(safe - requested, axis=1)
        return SafetyFilterResult(safe, interventions, correction)


def _first_entry_fraction(start: np.ndarray, end: np.ndarray, centre: np.ndarray, radius: float) -> float | None:
    """Return the first segment fraction entering the radius, or ``None``."""
    offset = start - centre
    direction = end - start
    a = float(direction @ direction)
    if a <= 1e-18:
        return None
    # A motion starting inside the buffer is not pushed farther away.  It is
    # only corrected if its endpoint would violate the physical safe radius.
    if np.linalg.norm(offset) < radius:
        return 0.0 if np.linalg.norm(end - centre) < radius else None
    b = 2.0 * float(offset @ direction)
    c = float(offset @ offset - radius * radius)
    discriminant = b * b - 4.0 * a * c
    if discriminant < 0.0:
        return None
    first = (-b - np.sqrt(max(discriminant, 0.0))) / (2.0 * a)
    return float(first) if 0.0 <= first <= 1.0 else None


def _positions(values: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.ndim != 2 or result.shape[1] != 3 or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite (N, 3) array.")
    return result
