"""Unit tests for the public ``chopstick.spaces``, ``chopstick.rewards``, and ``chopstick.wrappers`` modules."""

from __future__ import annotations

import chopstick
import gymnasium as gym
import numpy as np
import pytest
from chopstick import rewards, spaces, wrappers
from chopstick_rl.environment.mock_unity import MockUnityBridge


def test_spaces_match_chopstick_env() -> None:
    """Space constructors match ChopstickEnv's observation and action spaces."""
    obs_space = spaces.make_observation_space()
    cont_space = spaces.make_action_space("continuous")
    disc_space = spaces.make_action_space("discrete")

    env_cont = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
    env_disc = chopstick.make(
        "SuperHeavyCatch-v0",
        use_unity=False,
        config={"environment": {"control_mode": "discrete"}},
    )
    try:
        assert obs_space == env_cont.observation_space
        assert cont_space == env_cont.action_space
        assert disc_space == env_disc.action_space
        assert spaces.API_VERSION == 2
    finally:
        env_cont.close()
        env_disc.close()


def test_spaces_reject_unknown_control_mode() -> None:
    with pytest.raises(ValueError, match="unknown control_mode"):
        spaces.make_action_space("hybrid")


def test_decode_discrete_action_bounds() -> None:
    decoded = spaces.decode_discrete_action(0)
    assert decoded.shape == (spaces.ACTION_SIZE,)
    assert decoded.dtype == np.float32
    with pytest.raises(ValueError, match="discrete action"):
        spaces.decode_discrete_action(spaces.DISCRETE_ACTIONS)
    with pytest.raises(ValueError, match="discrete action"):
        spaces.decode_discrete_action(-1)
    with pytest.raises(TypeError, match="integer"):
        spaces.decode_discrete_action(1.9)


def test_rewards_extract_sum_and_weighted() -> None:
    info = {
        "reward_progress": 1.0,
        "reward_alignment": 0.5,
        "reward_orientation": 0.25,
        "reward_velocity": -0.1,
        "reward_angular": -0.05,
        "reward_fuel": -0.02,
        "reward_time": -0.01,
        "reward_terminal": 0.0,
        "reward_descent": 0.2,
        "reward_lateral_velocity": -0.03,
        "reward_action": 0.0,
        "unrelated_key": 999.0,
    }
    full = rewards.extract_reward_breakdown(info)
    assert set(full) == set(rewards.ALL_REWARD_KEYS)
    assert "unrelated_key" not in full

    required_only = rewards.extract_reward_breakdown(info, include_extra=False)
    assert set(required_only) == set(rewards.REQUIRED_REWARD_KEYS)

    expected_sum = sum(full.values())
    assert rewards.sum_reward_components(info) == pytest.approx(expected_sum)

    weighted = rewards.compute_weighted_reward(
        info,
        {"reward_progress": 2.0, "reward_time": 0.0},
        default_weight=1.0,
    )
    assert weighted == pytest.approx(expected_sum + 1.0 - (-0.01))


def test_rewards_reject_unknown_weight_keys() -> None:
    with pytest.raises(ValueError, match="unknown reward component"):
        rewards.compute_weighted_reward({"reward_progress": 1.0}, {"reward_bogus": 1.0})


def test_clip_continuous_action_wrapper() -> None:
    env = wrappers.ClipContinuousAction(
        chopstick.make("SuperHeavyCatch-v0", use_unity=False)
    )
    try:
        env.reset(seed=0)
        # Out-of-bounds continuous actions are clipped instead of raising ValueError.
        obs, reward, terminated, truncated, info = env.step([2.5] + [-3.0] * 7)
        assert obs.shape == (36,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

        with pytest.raises(ValueError, match="non-finite"):
            env.step([float("nan")] + [0.0] * 7)
        with pytest.raises(ValueError, match="shape"):
            env.step([0.0] * 3)
        with pytest.raises(ValueError, match="shape"):
            env.step(np.zeros((8, 1), dtype=np.float32))
        with pytest.raises(ValueError, match="shape"):
            env.step(np.zeros((1, 8), dtype=np.float32))
    finally:
        env.close()


def test_clip_continuous_action_rejects_discrete_env() -> None:
    env = chopstick.make(
        "SuperHeavyCatch-v0",
        use_unity=False,
        config={"environment": {"control_mode": "discrete"}},
    )
    try:
        with pytest.raises(TypeError, match="Box"):
            wrappers.ClipContinuousAction(env)
    finally:
        env.close()


def test_clip_continuous_action_forwards_arm_closed() -> None:
    bridge = MockUnityBridge()
    env = wrappers.ClipContinuousAction(
        chopstick.make("SuperHeavyCatch-v0", bridge=bridge)
    )
    try:
        env.reset(seed=0)
        env.step([0.5] + [0.0] * 7, arm_closed=True)
        assert bridge.mechanism.commanded_closed is True
    finally:
        env.close()


def test_stacked_wrappers_forward_arm_closed() -> None:
    bridge = MockUnityBridge()
    env = wrappers.EpisodeMetricsWrapper(
        wrappers.WeightedRewardWrapper(
            wrappers.ClipContinuousAction(
                chopstick.make("SuperHeavyCatch-v0", bridge=bridge)
            ),
            {"reward_progress": 1.0},
        )
    )
    try:
        env.reset(seed=0)
        env.step([0.5] + [0.0] * 7, arm_closed=True)
        assert bridge.mechanism.commanded_closed is True
    finally:
        env.close()


def test_weighted_reward_wrapper() -> None:
    base = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
    env = wrappers.WeightedRewardWrapper(base, {"reward_progress": 2.0})
    try:
        env.reset(seed=0)
        _, reward, _, _, info = env.step([0.5] + [0.0] * 7)
        assert "raw_reward" in info
        assert reward == pytest.approx(2.0 * float(info["reward_progress"]))
    finally:
        env.close()


def test_weighted_reward_wrapper_rejects_unknown_keys() -> None:
    base = chopstick.make("SuperHeavyCatch-v0", use_unity=False)
    try:
        with pytest.raises(ValueError, match="unknown reward component"):
            wrappers.WeightedRewardWrapper(base, {"not_a_reward": 1.0})
    finally:
        base.close()


def test_episode_metrics_wrapper() -> None:
    env = wrappers.EpisodeMetricsWrapper(
        chopstick.make("SuperHeavyCatch-v0", use_unity=False)
    )
    try:
        env.reset(seed=0)
        total = 0.0
        steps = 0
        last_info: dict = {}
        while True:
            _, reward, terminated, truncated, last_info = env.step(
                env.action_space.sample()
            )
            total += reward
            steps += 1
            if terminated or truncated:
                break
        assert "episode_metrics" in last_info
        metrics = last_info["episode_metrics"]
        assert metrics["steps"] == steps
        assert metrics["return"] == pytest.approx(total)
        assert isinstance(metrics["catch_success"], bool)
        assert isinstance(metrics["fuel_used"], float)
        assert isinstance(metrics["termination_reason"], str)
        assert isinstance(env, gym.Wrapper)
    finally:
        env.close()
