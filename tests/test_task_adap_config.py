"""Configuration contract for the reward-weight adaptation variant."""

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRAINER_PATH = ROOT / "scripts" / "train_jointppo.py"


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location("train_jointppo_for_test", TRAINER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_task_adap_config_inherits_the_baseline_except_for_reward_weighting():
    trainer = _load_trainer_module()
    baseline = trainer.load_config(ROOT / "configs" / "default.yaml")
    adaptive = trainer.load_config(ROOT / "configs" / "task_adap.yaml")

    expected = trainer._merge_mapping(
        baseline,
        {
            "reward": {
                "mode": "task_adaptive",
                "task_adaptive": adaptive["reward"]["task_adaptive"],
            }
        },
    )
    assert adaptive == expected
    assert adaptive["training"] == baseline["training"]
    assert adaptive["environment"] == baseline["environment"]


def test_task_context_config_only_adds_the_explicit_task_context_input():
    trainer = _load_trainer_module()
    adaptive = trainer.load_config(ROOT / "configs" / "task_adap.yaml")
    context = trainer.load_config(ROOT / "configs" / "task_adap_context.yaml")

    assert context == trainer._merge_mapping(adaptive, {"task_context": {"enabled": True}})


def test_critic_weight_config_only_appends_dynamic_weights_to_the_critic():
    trainer = _load_trainer_module()
    adaptive = trainer.load_config(ROOT / "configs" / "task_adap.yaml")
    critic_weight = trainer.load_config(ROOT / "configs" / "task_adap_critic_weight.yaml")

    assert critic_weight == trainer._merge_mapping(
        adaptive,
        {"task_context": {"enabled": True, "actor": False, "critic": True, "features": "dynamic_weights"}},
    )


def test_cross_attention_config_only_adds_the_task_token_attention_layer():
    trainer = _load_trainer_module()
    critic_weight = trainer.load_config(ROOT / "configs" / "task_adap_critic_weight.yaml")
    cross_attention = trainer.load_config(ROOT / "configs" / "task_adap_cross_attention.yaml")

    assert cross_attention == trainer._merge_mapping(
        critic_weight, {"task_cross_attention": {"enabled": True, "num_heads": 4}},
    )


def test_fw_cross_attention_config_preserves_the_fixed_weight_baseline():
    trainer = _load_trainer_module()
    baseline = trainer.load_config(ROOT / "configs" / "default.yaml")
    fw_cross_attention = trainer.load_config(ROOT / "configs" / "fw_cross_attention.yaml")

    assert fw_cross_attention == trainer._merge_mapping(
        baseline, {"task_cross_attention": {"enabled": True, "num_heads": 4}},
    )


def test_fw_fusion_autoregressive_config_only_changes_actor_structure():
    trainer = _load_trainer_module()
    baseline = trainer.load_config(ROOT / "configs" / "default.yaml")
    fusion = trainer.load_config(ROOT / "configs" / "fw_fusion_autoregressive.yaml")

    assert fusion == trainer._merge_mapping(
        baseline, {"training": {"joint_ppo": {"actor_architecture": "fusion_action_tokens"}}},
    )
