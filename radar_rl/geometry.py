"""LLA and local ENU geometry utilities.

External positions use ``[longitude_deg, latitude_deg, altitude_m]``.  Agents
and optimisers can use local ``[east_m, north_m, up_m]`` (ENU) coordinates.
"""

import numpy as np

WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257_223_563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def _as_positions(values: np.ndarray, name: str) -> tuple[np.ndarray, bool]:
    array = np.asarray(values, dtype=float)
    single = array.shape == (3,)
    if single:
        array = array[None, :]
    if array.ndim != 2 or array.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (N, 3), got {array.shape}.")
    return array, single


def lla_to_ecef(lla: np.ndarray) -> np.ndarray:
    """Convert LLA ``[lon_deg, lat_deg, alt_m]`` to ECEF metres."""
    positions, single = _as_positions(lla, "lla")
    if np.any(np.abs(positions[:, 1]) > 90.0):
        raise ValueError("latitude must be in [-90, 90] degrees.")
    lon, lat = np.deg2rad(positions[:, 0]), np.deg2rad(positions[:, 1])
    radius = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    ecef = np.column_stack(((radius + positions[:, 2]) * np.cos(lat) * np.cos(lon),
                            (radius + positions[:, 2]) * np.cos(lat) * np.sin(lon),
                            (radius * (1.0 - WGS84_E2) + positions[:, 2]) * np.sin(lat)))
    return ecef[0] if single else ecef


def ecef_to_lla(ecef: np.ndarray) -> np.ndarray:
    """Convert ECEF metres to LLA ``[lon_deg, lat_deg, alt_m]``."""
    points, single = _as_positions(ecef, "ecef")
    x, y, z = points.T
    lon, horizontal = np.arctan2(y, x), np.hypot(x, y)
    lat = np.arctan2(z, horizontal * (1.0 - WGS84_E2))
    for _ in range(8):
        radius = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
        alt = horizontal / np.cos(lat) - radius
        lat = np.arctan2(z, horizontal * (1.0 - WGS84_E2 * radius / (radius + alt)))
    radius = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    alt = horizontal / np.cos(lat) - radius
    lla = np.column_stack((np.rad2deg(lon), np.rad2deg(lat), alt))
    return lla[0] if single else lla


def lla_to_enu(lla: np.ndarray, reference_lla: np.ndarray) -> np.ndarray:
    """Convert LLA positions to local ENU metres relative to one LLA reference."""
    reference, _ = _as_positions(reference_lla, "reference_lla")
    if len(reference) != 1:
        raise ValueError("reference_lla must describe exactly one position.")
    delta, single = _as_positions(lla_to_ecef(lla) - lla_to_ecef(reference[0]), "ecef delta")
    lon, lat = np.deg2rad(reference[0, :2])
    rotation = np.array(((-np.sin(lon), np.cos(lon), 0.0),
                         (-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)),
                         (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))))
    enu = delta @ rotation.T
    return enu[0] if single else enu


def enu_to_lla(enu: np.ndarray, reference_lla: np.ndarray) -> np.ndarray:
    """Convert local ENU metres to LLA relative to one LLA reference."""
    reference, _ = _as_positions(reference_lla, "reference_lla")
    if len(reference) != 1:
        raise ValueError("reference_lla must describe exactly one position.")
    local, single = _as_positions(enu, "enu")
    lon, lat = np.deg2rad(reference[0, :2])
    rotation = np.array(((-np.sin(lon), np.cos(lon), 0.0),
                         (-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)),
                         (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))))
    lla = ecef_to_lla(local @ rotation + lla_to_ecef(reference[0]))
    return lla[0] if single else lla


def distance(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(p1, dtype=float) - np.asarray(p2, dtype=float)))


def unit_vector(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    vector = np.asarray(dst, dtype=float) - np.asarray(src, dtype=float)
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        raise ValueError("src and dst must be different positions.")
    return vector / norm
