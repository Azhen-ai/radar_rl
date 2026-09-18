import numpy as np

from radar_rl.agents import JointPPOAgent, RandomAgent
from radar_rl.geometry import enu_to_lla, lla_to_enu
from radar_rl.dataclasss import JointRadarState, RadarObservation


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


class _StubJointPPO:
    def __init__(self):
        self.updated_with = None

    def act(self, observations, physical_directions, global_state, *, deterministic):
        assert observations.shape == (2, 3)  # local observation + one physical feature
        assert physical_directions.shape == (2, 6)
        assert deterministic
        return np.array([[1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0]]), np.array([-0.2, -0.3]), 1.25

    def update(self, batch, **kwargs):
        self.updated_with = (batch, kwargs)
        return {"actor_loss": 0.5}


def test_joint_ppo_agent_generates_fixed_altitude_joint_destinations_and_delegates_update():
    reference = np.array([116.4, 39.9, 50.0])
    positions = enu_to_lla(np.array([[0.0, 0.0, 100.0], [100.0, 0.0, 200.0]]), reference)
    state = JointRadarState(
        detector_positions=positions,
        reference_lla=reference,
        observations=np.array([[1.0, 2.0], [3.0, 4.0]]),
        physical_directions=np.array([
            [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]],
            [[0.0, 1.0], [1.0, 0.0], [0.0, -1.0]],
        ]),
        physical_features=np.array([[0.1], [0.2]]),
        action_distances_m=np.array([10.0, 20.0]),
        global_state=np.array([9.0]),
    )
    policy = _StubJointPPO()
    agent = JointPPOAgent(policy)

    actions = agent.act(state, deterministic=True)
    destinations = lla_to_enu(np.stack([action.destination for action in actions]), reference)

    assert np.allclose(destinations, [[10.0, 0.0, 100.0], [120.0, 0.0, 200.0]], atol=1e-4)
    assert np.allclose(agent.last_policy_step.weights.sum(axis=1), 1.0)
    assert np.allclose(agent.last_policy_step.residual, 0.0)
    assert agent.update("batch", epochs=2) == {"actor_loss": 0.5}
    assert policy.updated_with == ("batch", {"epochs": 2})
