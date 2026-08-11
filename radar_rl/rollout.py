"""Single-episode environment interaction and trajectory collection."""

from collections.abc import Sequence
from typing import Any


def run_episode(env, agents, max_steps: int | None = None, *, seed: int | None = None) -> list[dict[str, Any]]:
    """Run one multi-radar episode and return state snapshots for each step."""
    observations = env.reset(seed=seed)
    if not isinstance(observations, Sequence):
        observations = [observations]
    if not isinstance(agents, Sequence):
        agents = [agents]
    if len(agents) != len(observations):
        raise ValueError("agents must contain one agent per radar observation.")

    episode_limit = max_steps if max_steps is not None else env._task_option("max_steps", 100)
    if not isinstance(episode_limit, int) or episode_limit <= 0:
        raise ValueError("max_steps must be a positive integer.")

    trajectory: list[dict[str, Any]] = []
    for _ in range(episode_limit):
        before_detector_positions = env.state.detector_positions.copy()
        before_target_positions = env.state.target_positions.copy()
        actions = [agent.act(observation) for agent, observation in zip(agents, observations)]
        next_observations, reward, terminated, truncated, info = env.step(actions)
        trajectory.append(
            {
                "step_index": env.state.step_index,
                "detector_positions_before": before_detector_positions,
                "target_positions_before": before_target_positions,
                "detector_positions_after": env.state.detector_positions.copy(),
                "target_positions_after": env.state.target_positions.copy(),
                "actions": actions,
                "reward": float(reward),
                "terminated": bool(terminated),
                "truncated": bool(truncated),
                "info": info,
            }
        )
        observations = next_observations
        if terminated or truncated:
            break
    return trajectory
