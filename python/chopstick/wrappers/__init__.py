"""Gymnasium convenience wrappers for the public CHOPSTICK API.

Ownership & Versioning
----------------------
This module is part of the stable :mod:`chopstick` public facade and tracks
``API_VERSION = 2``.  All wrappers conform to ``gymnasium.Wrapper`` /
``gymnasium.ActionWrapper`` and preserve the underlying ``ChopstickEnv``
contract.

Compatibility & Deprecation
---------------------------
Wrapper constructors and ``info`` keys added by wrappers are stable within
``API_VERSION = 2``.  Breaking signature or behavior changes will emit a
``DeprecationWarning`` for at least one minor release and increment
``API_VERSION``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import numpy as np
from chopstick_rl.environment.unity_bridge import EXPECTED_OBSERVATION_VERSION

from chopstick.rewards import ALL_REWARD_KEYS, compute_weighted_reward

API_VERSION: int = EXPECTED_OBSERVATION_VERSION


class ClipContinuousAction(gym.ActionWrapper):
    """Clip continuous actions to ``env.action_space`` bounds before stepping.

    ``ChopstickEnv`` rejects out-of-bounds continuous actions with ``ValueError``.
    Wrapping the environment with ``ClipContinuousAction`` allows policies that
    emit slightly unclipped outputs (for example, Gaussian actors) to step
    safely while still rejecting non-finite values or wrong shapes.

    Examples
    --------
    >>> import chopstick
    >>> from chopstick.wrappers import ClipContinuousAction
    >>> env = ClipContinuousAction(chopstick.make("SuperHeavyCatch-v0", use_unity=False))
    >>> obs, _ = env.reset(seed=0)
    >>> obs, reward, terminated, truncated, info = env.step([2.0] + [-2.0] * 7)
    >>> obs.shape
    (36,)
    >>> env.close()
    """

    def __init__(self, env: gym.Env) -> None:
        if not isinstance(env.action_space, gym.spaces.Box):
            raise TypeError(
                "ClipContinuousAction requires a Box (continuous) action_space; "
                f"got {type(env.action_space).__name__}"
            )
        super().__init__(env)

    def action(self, action: Any) -> np.ndarray:
        """Validate shape/finiteness and clip ``action`` to ``action_space`` bounds."""
        box = self.action_space
        assert isinstance(box, gym.spaces.Box)
        arr = np.asarray(action, dtype=np.float32)
        if arr.shape != box.shape:
            raise ValueError(f"action must have shape {box.shape}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("action contains a non-finite value")
        return np.clip(arr, box.low, box.high).astype(np.float32, copy=False)

    def step(
        self, action: Any, **kwargs: Any
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        """Forward clipped actions and Chopstick-specific step arguments."""
        obs, reward, terminated, truncated, info = self.env.step(
            self.action(action), **kwargs
        )
        return obs, float(reward), terminated, truncated, info


class WeightedRewardWrapper(gym.Wrapper):
    """Replace the step reward with a custom weighted sum of ``info`` components.

    The original scalar reward is preserved as ``info["raw_reward"]``.
    """

    def __init__(
        self,
        env: gym.Env,
        weights: Mapping[str, float],
        *,
        default_weight: float = 0.0,
    ) -> None:
        unknown = sorted(set(weights) - set(ALL_REWARD_KEYS))
        if unknown:
            raise ValueError(
                f"unknown reward component(s): {unknown}; "
                f"valid keys are {list(ALL_REWARD_KEYS)}"
            )
        super().__init__(env)
        self.weights = {key: float(value) for key, value in weights.items()}
        self.default_weight = float(default_weight)

    def step(
        self, action: Any, **kwargs: Any
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action, **kwargs)
        shaped = compute_weighted_reward(
            info, self.weights, default_weight=self.default_weight
        )
        updated_info = dict(info)
        updated_info["raw_reward"] = float(reward)
        return obs, shaped, terminated, truncated, updated_info


class EpisodeMetricsWrapper(gym.Wrapper):
    """Track episode length and return, attaching ``info['episode_metrics']`` at episode end."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self._steps = 0
        self._return = 0.0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Any, dict[str, Any]]:
        self._steps = 0
        self._return = 0.0
        return self.env.reset(seed=seed, options=options)

    def step(
        self, action: Any, **kwargs: Any
    ) -> tuple[Any, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action, **kwargs)
        self._steps += 1
        self._return += float(reward)
        if terminated or truncated:
            updated_info = dict(info)
            updated_info["episode_metrics"] = {
                "steps": self._steps,
                "return": self._return,
                "catch_success": bool(info.get("catch_success", False)),
                "fuel_used": float(info.get("fuel_used", 0.0)),
                "termination_reason": str(info.get("termination_reason", "")),
            }
            return obs, float(reward), terminated, truncated, updated_info
        return obs, float(reward), terminated, truncated, info


__all__ = [
    "API_VERSION",
    "ClipContinuousAction",
    "EpisodeMetricsWrapper",
    "WeightedRewardWrapper",
]
