"""Exhaustive coverage of the 3^8 discrete action grid.

A discrete index is an eight-digit base-3 number. The least significant digit
is channel 0 and each later channel uses the next digit:

    0    throttle                       0, 0.5, 1
    1-2  gimbal X, gimbal Z            -1, 0, +1
    3-5  RCS pitch, yaw, roll          -1, 0, +1
    6-7  grid-fin pitch and yaw pairs  -1, 0, +1

Trained discrete policies depend on this order.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from chopstick_rl.environment.chopstick_env import (
    DISCRETE_ACTIONS,
    ChopstickEnv,
    decode_discrete_action,
)
from chopstick_rl.environment.unity_bridge import ACTION_SIZE

THROTTLE_LEVELS = (0.0, 0.5, 1.0)
AXIS_LEVELS = (-1.0, 0.0, 1.0)
CHANNEL_LEVELS = (THROTTLE_LEVELS, *(AXIS_LEVELS for _ in range(ACTION_SIZE - 1)))


def encode(action: np.ndarray) -> int:
    """Map a physical action back to its index, using only the documented grid.

    ``tuple.index`` raises ``ValueError`` for a value outside the grid.
    """
    return sum(
        levels.index(value) * 3**channel
        for channel, (levels, value) in enumerate(
            zip(CHANNEL_LEVELS, action.tolist(), strict=True)
        )
    )


def test_every_index_round_trips_to_a_unique_action() -> None:
    """All 6,561 indices decode to distinct grid actions and map back."""
    actions = set()
    for index in range(DISCRETE_ACTIONS):
        action = decode_discrete_action(index)
        assert action.shape == (ACTION_SIZE,)
        assert action.dtype == np.float32
        assert encode(action) == index
        actions.add(tuple(action.tolist()))
    assert len(actions) == DISCRETE_ACTIONS == 6561


@pytest.mark.parametrize("channel", range(ACTION_SIZE))
def test_each_channel_follows_its_own_digit(channel: int) -> None:
    """Changing one base-3 digit changes only the matching channel."""
    for digit, expected in enumerate(CHANNEL_LEVELS[channel]):
        action = decode_discrete_action(digit * 3**channel)
        lowest = decode_discrete_action(0)
        lowest[channel] = expected
        np.testing.assert_array_equal(action, lowest)


@pytest.mark.parametrize(
    ("action", "error"),
    [
        pytest.param(-1, ValueError, id="negative"),
        pytest.param(DISCRETE_ACTIONS, ValueError, id="oversized"),
        pytest.param(1.9, TypeError, id="non-integral"),
        pytest.param(1.0, TypeError, id="integral-float"),
        pytest.param(True, TypeError, id="bool"),
        pytest.param(np.True_, TypeError, id="numpy-bool"),
    ],
)
def test_invalid_actions_never_reach_the_bridge(
    action: Any, error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bad input fails in the decoder and in ``step``, before a bridge call."""
    with pytest.raises(error, match="discrete"):
        decode_discrete_action(action)

    env = ChopstickEnv(
        config={"environment": {"control_mode": "discrete"}}, use_unity=False
    )
    try:
        env.reset(seed=0)
        sent: list[Any] = []
        monkeypatch.setattr(env.bridge, "step", sent.append)
        with pytest.raises(error, match="discrete"):
            env.step(action)
        assert sent == []
    finally:
        env.close()
