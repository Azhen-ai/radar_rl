import numpy as np

from radar_rl.agents import RandomAgent
from radar_rl.geometry import enu_to_lla, lla_to_enu
from radar_rl.models import RadarObservation


def test_lla_enu_round_trip():
    reference = np.array([116.4, 39.9, 50.0])
    enu = np.array([[1000.0, -500.0, 120.0], [-800.0, 1200.0, -30.0]])
    assert np.allclose(lla_to_enu(enu_to_lla(enu, reference), reference), enu, atol=1e-4)


def test_random_agent_returns_one_radar_destination():
    observation = RadarObservation(detector_id=1, self_position=np.array([116.41, 39.91, 110.0]))
    action = RandomAgent(detector_id=1, seed=1, enu_lower=(0, 0, 0), enu_upper=(1, 1, 1)).act(observation)
    assert action.destination.shape == (3,)
    assert action.local_destination.shape == (3,)
    assert np.all(action.local_destination >= 0)
    assert np.all(action.local_destination <= 1)
