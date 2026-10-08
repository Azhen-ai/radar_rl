import numpy as np

from radar_rl.algorithms.JointPPO import JointRolloutBuffer
from radar_rl.safety import ThreatZoneSafetyFilter


def test_threat_filter_leaves_safe_segments_unchanged():
    result = ThreatZoneSafetyFilter(margin_m=1.0).filter(
        np.array([[10.0, 0.0, 0.0]]), np.array([[12.0, 0.0, 0.0]]),
        np.zeros(3), 5.0,
    )

    assert not result.interventions[0]
    assert np.allclose(result.destinations_enu, [[12.0, 0.0, 0.0]])
    assert result.correction_m[0] == 0.0


def test_threat_filter_projects_first_entry_even_when_endpoint_is_safe():
    result = ThreatZoneSafetyFilter(margin_m=1.0).filter(
        np.array([[-10.0, 0.0, 0.0]]), np.array([[10.0, 0.0, 0.0]]),
        np.zeros(3), 5.0,
    )

    assert result.interventions[0]
    assert np.allclose(result.destinations_enu[0], [-6.0, 0.0, 0.0])
    assert result.correction_m[0] == 16.0


def test_safety_labels_mark_future_filter_intervention_without_crossing_episode_boundary():
    buffer = JointRolloutBuffer()
    for index in range(3):
        buffer.add(
            np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 6)), np.zeros(1),
            0.0, 0.0, index == 2, intervention=index == 1,
        )
    buffer.compute_returns_and_advantages()
    buffer.compute_safety_labels(horizon=2)

    assert np.array_equal(buffer.safety_labels, [1.0, 1.0, 0.0])


def test_multi_episode_rollout_gae_does_not_leak_across_done_boundary():
    buffer = JointRolloutBuffer(gamma=1.0, gae_lambda=1.0)
    for reward, done in ((1.0, False), (2.0, True), (3.0, True)):
        buffer.add(
            np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 6)), np.zeros(1),
            reward, 0.0, done,
        )

    buffer.compute_returns_and_advantages()

    # Episode 1 has returns [3, 2]; the following episode's reward must not
    # propagate backward through its terminal transition.
    assert np.allclose(buffer.advantages, [3.0, 2.0, 3.0])
