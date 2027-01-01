"""Reward component helpers for the public CHOPSTICK API.

Ownership & Versioning
----------------------
This module is part of the stable :mod:`chopstick` public facade and tracks
``API_VERSION = 2``.  It operates solely on the public ``info`` dictionary
returned by ``ChopstickEnv.reset()`` and ``ChopstickEnv.step()``. Callers do
not need to import internal Unity or learner code.

Compatibility & Deprecation
---------------------------
The 8 required and 3 extra reward component keys are frozen for
``API_VERSION = 2``.  New optional keys may be added in minor releases;
renaming or removing documented keys requires a ``DeprecationWarning`` for at
least one minor release and an ``API_VERSION`` bump.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from chopstick_rl.environment.unity_bridge import EXPECTED_OBSERVATION_VERSION

API_VERSION: int = EXPECTED_OBSERVATION_VERSION

REQUIRED_REWARD_KEYS: tuple[str, ...] = (
    "reward_progress",
    "reward_alignment",
    "reward_orientation",
    "reward_velocity",
    "reward_angular",
    "reward_fuel",
    "reward_time",
    "reward_terminal",
)

EXTRA_REWARD_KEYS: tuple[str, ...] = (
    "reward_descent",
    "reward_lateral_velocity",
    "reward_action",
)

ALL_REWARD_KEYS: tuple[str, ...] = (*REQUIRED_REWARD_KEYS, *EXTRA_REWARD_KEYS)


def extract_reward_breakdown(
    info: Mapping[str, Any],
    *,
    include_extra: bool = True,
) -> dict[str, float]:
    """Extract documented reward components from an environment ``info`` mapping.

    Parameters
    ----------
    info:
        Diagnostic mapping returned by ``reset()`` or ``step()``.
    include_extra:
        When ``True`` (default), include the three optional extra components
        (``reward_descent``, ``reward_lateral_velocity``, ``reward_action``)
        when present in ``info``.

    Examples
    --------
    >>> from chopstick.rewards import extract_reward_breakdown
    >>> breakdown = extract_reward_breakdown({"reward_progress": 0.5, "reward_time": -0.1})
    >>> breakdown
    {'reward_progress': 0.5, 'reward_time': -0.1}
    """
    keys = ALL_REWARD_KEYS if include_extra else REQUIRED_REWARD_KEYS
    return {key: float(info[key]) for key in keys if key in info}


def sum_reward_components(info: Mapping[str, Any]) -> float:
    """Return the sum of all documented reward components present in ``info``."""
    return float(sum(float(info[key]) for key in ALL_REWARD_KEYS if key in info))


def compute_weighted_reward(
    info: Mapping[str, Any],
    weights: Mapping[str, float],
    *,
    default_weight: float = 0.0,
) -> float:
    """Compute a custom weighted sum over documented reward components in ``info``.

    Unknown keys in ``weights`` raise ``ValueError`` so typos fail loudly.
    """
    unknown = sorted(set(weights) - set(ALL_REWARD_KEYS))
    if unknown:
        raise ValueError(
            f"unknown reward component(s): {unknown}; "
            f"valid keys are {list(ALL_REWARD_KEYS)}"
        )
    total = 0.0
    for key in ALL_REWARD_KEYS:
        if key in info:
            weight = float(weights.get(key, default_weight))
            total += weight * float(info[key])
    return float(total)


__all__ = [
    "ALL_REWARD_KEYS",
    "API_VERSION",
    "EXTRA_REWARD_KEYS",
    "REQUIRED_REWARD_KEYS",
    "compute_weighted_reward",
    "extract_reward_breakdown",
    "sum_reward_components",
]
