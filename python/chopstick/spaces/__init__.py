"""Action and observation space constructors for the public CHOPSTICK API.

Ownership & Versioning
----------------------
This module is part of the stable :mod:`chopstick` public facade.  Space
definitions track ``API_VERSION = 2`` (the 36-float numerical observation
contract and 8-channel / 6561-discrete action contract).

Compatibility & Deprecation
---------------------------
Existing space shapes, dtypes, and bounds are frozen for ``API_VERSION = 2``.
Additive helpers may be introduced in minor releases; any breaking change to
space geometry or control-mode names will emit a ``DeprecationWarning`` for at
least one minor release and increment ``API_VERSION``.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from chopstick_rl.environment.chopstick_env import (
    DISCRETE_ACTIONS,
    OBSERVATION_SANITY_HIGH,
    OBSERVATION_SANITY_LOW,
    decode_discrete_action,
)
from chopstick_rl.environment.unity_bridge import (
    ACTION_SIZE,
    EXPECTED_OBSERVATION_VERSION,
    OBSERVATION_SIZE,
)

API_VERSION: int = EXPECTED_OBSERVATION_VERSION
CONTROL_MODES: tuple[str, ...] = ("continuous", "discrete")


def make_observation_space() -> gym.spaces.Box:
    """Return the standard 36-float CHOPSTICK observation space.

    Examples
    --------
    >>> from chopstick.spaces import make_observation_space
    >>> space = make_observation_space()
    >>> space.shape
    (36,)
    """
    return gym.spaces.Box(
        low=OBSERVATION_SANITY_LOW,
        high=OBSERVATION_SANITY_HIGH,
        shape=(OBSERVATION_SIZE,),
        dtype=np.float32,
    )


def make_action_space(control_mode: str = "continuous") -> gym.spaces.Space:
    """Return the CHOPSTICK action space for ``'continuous'`` or ``'discrete'`` mode.

    Examples
    --------
    >>> from chopstick.spaces import make_action_space
    >>> make_action_space("continuous").shape
    (8,)
    >>> int(make_action_space("discrete").n)
    6561
    """
    if control_mode == "continuous":
        return gym.spaces.Box(
            low=np.array([0.0] + [-1.0] * (ACTION_SIZE - 1), dtype=np.float32),
            high=np.ones(ACTION_SIZE, dtype=np.float32),
            dtype=np.float32,
        )
    if control_mode == "discrete":
        return gym.spaces.Discrete(DISCRETE_ACTIONS)
    raise ValueError(
        f"unknown control_mode {control_mode!r}; expected one of {CONTROL_MODES}"
    )


__all__ = [
    "ACTION_SIZE",
    "API_VERSION",
    "CONTROL_MODES",
    "DISCRETE_ACTIONS",
    "OBSERVATION_SANITY_HIGH",
    "OBSERVATION_SANITY_LOW",
    "OBSERVATION_SIZE",
    "decode_discrete_action",
    "make_action_space",
    "make_observation_space",
]
