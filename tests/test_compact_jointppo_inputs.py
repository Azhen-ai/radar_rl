import copy
from pathlib import Path

from radar_rl.environment import RadarEnvironment
from scripts.train_jointppo import build_agent, load_config


ROOT = Path(__file__).resolve().parents[1]


def test_compact_relative_layout_removes_repeated_token_and_global_features():
    config = load_config(ROOT / "configs" / "fw_compact_inputs.yaml")
    state = RadarEnvironment(config).reset(seed=7, joint=True)

    assert state.observations.shape == (3, 2)
    assert state.physical_features.shape == (3, 4)
    assert state.policy_observations.shape == (3, 6)
    assert state.physical_directions.shape == (3, 3, 2)
    assert state.global_state.shape == (4,)

    policy = build_agent(config, state, "cpu").policy
    assert policy.actor.observation_dim == 6
    assert policy.actor.global_context_dim == 4
    assert policy.critic.network[0].in_features == 40  # 3 * (6 + 6) + 4
    assert policy.safety_critic.network[0].in_features == 58  # 3 * (6 + 6 + 6) + 4


def test_full_layout_is_unchanged_by_compact_feature_support():
    config = load_config(ROOT / "configs" / "default.yaml")
    state = RadarEnvironment(copy.deepcopy(config)).reset(seed=7, joint=True)

    assert state.policy_observations.shape == (3, 12)
    assert state.global_state.shape == (17,)


def test_fusion_compact_config_combines_only_fusion_actor_and_compact_inputs():
    config = load_config(ROOT / "configs" / "fw_fusion_autoregressive_compact_inputs.yaml")
    state = RadarEnvironment(config).reset(seed=7, joint=True)
    policy = build_agent(config, state, "cpu").policy

    assert policy.actor.architecture == "fusion_action_tokens"
    assert policy.actor.observation_dim == 6
    assert policy.actor.global_context_dim == 4
