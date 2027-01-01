"""Robustness tests for malformed, oversized, duplicate, and stale UDP packets.

Covers both the Python client (UnityBridge) and local mock server
(MockUnityServer) over real loopback UDP sockets with bounded timeouts.
"""

from __future__ import annotations

import errno
import json
import socket
import threading
from collections.abc import Callable
from typing import Any, Self

import numpy as np
import pytest
from chopstick_rl.environment.mock_unity import (
    MockUnityBridge,
    MockUnityServer,
    free_port,
)
from chopstick_rl.environment.unity_bridge import (
    ACTION_SIZE,
    EXPECTED_OBSERVATION_VERSION,
    OBSERVATION_SIZE,
    BridgeConfig,
    BridgeProtocolError,
    UnityBridge,
)

MAX_ERROR_RESPONSE_BYTES = 512


def _valid_response(episode_id: int = 1, step_index: int = 0) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "step_index": step_index,
        "observation": [0.0] * OBSERVATION_SIZE,
        "reward": 0.0,
        "terminated": False,
        "truncated": False,
        "info": {"observation_version": EXPECTED_OBSERVATION_VERSION},
    }


def _valid_request(
    *,
    episode_id: int = 1,
    step_index: int = 0,
    reset: bool = False,
    seed: int = 7,
    action: list[float] | None = None,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "step_index": step_index,
        "action": [0.0] * ACTION_SIZE if action is None else action,
        "reset": reset,
        "seed": seed,
    }


def _send_raw_udp(port: int, payload: bytes, *, timeout: float = 1.0) -> bytes:
    """Send one raw UDP datagram and return the bounded reply."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        sock.sendto(payload, ("127.0.0.1", port))
        data, _ = sock.recvfrom(4096)
        return data


class _OneShotResponder:
    """Minimal UDP responder for testing UnityBridge client error handling."""

    def __init__(self, handler: Callable[[bytes], bytes | list[bytes]]) -> None:
        self.port = free_port()
        self._handler = handler
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(("127.0.0.1", self.port))
        self._sock.settimeout(1.0)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._stop.set()
        self._sock.close()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                raw, addr = self._sock.recvfrom(65535)
            except TimeoutError:
                continue
            except OSError:
                break
            reply = self._handler(raw)
            packets = reply if isinstance(reply, list) else [reply]
            for packet in packets:
                self._sock.sendto(packet, addr)


@pytest.fixture
def server() -> MockUnityServer:
    """Run a mock Unity worker on a free UDP port."""
    instance = MockUnityServer(free_port(), MockUnityBridge(seed=7))
    instance.start()
    yield instance
    instance.stop()


# ---------------------------------------------------------------------------
# Client path (UnityBridge)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_reply",
    [
        b"\xff\xfe\xfd\x80",
        b"{not valid json",
        b"",
        b"null",
        b"123",
        b"[1, 2, 3]",
        b'"plain string"',
    ],
    ids=[
        "invalid_utf8",
        "truncated_json",
        "empty_payload",
        "json_null",
        "json_number",
        "json_array",
        "json_string",
    ],
)
def test_client_rejects_invalid_utf8_and_malformed_json(raw_reply: bytes) -> None:
    """Client raises BridgeProtocolError on non-UTF-8 or non-object JSON replies."""
    with (
        _OneShotResponder(lambda _req: raw_reply) as responder,
        UnityBridge(BridgeConfig(port=responder.port, timeout_seconds=1.0)) as bridge,
        pytest.raises(BridgeProtocolError),
    ):
        bridge.reset(seed=7)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda r: r.update({"episode_id": True}),
        lambda r: r.update({"episode_id": "1"}),
        lambda r: r.update({"step_index": False}),
        lambda r: r.update({"step_index": "0"}),
        lambda r: r.update({"observation": "not_a_list"}),
        lambda r: r.update({"observation": [0.0] * (OBSERVATION_SIZE - 1)}),
        lambda r: r.update({"observation": [True] + [0.0] * (OBSERVATION_SIZE - 1)}),
        lambda r: r.update({"observation": [float("nan")] + [0.0] * (OBSERVATION_SIZE - 1)}),
        lambda r: r.update({"observation": [float("inf")] + [0.0] * (OBSERVATION_SIZE - 1)}),
        lambda r: r.update({"reward": "1.0"}),
        lambda r: r.update({"reward": True}),
        lambda r: r.update({"reward": float("nan")}),
        lambda r: r.update({"terminated": 1}),
        lambda r: r.update({"truncated": "false"}),
        lambda r: r.update({"info": []}),
    ],
    ids=[
        "episode_id_bool",
        "episode_id_str",
        "step_index_bool",
        "step_index_str",
        "observation_str",
        "observation_short",
        "observation_bool_elem",
        "observation_nan",
        "observation_inf",
        "reward_str",
        "reward_bool",
        "reward_nan",
        "terminated_int",
        "truncated_str",
        "info_list",
    ],
)
def test_client_rejects_wrong_response_field_types(
    mutator: Callable[[dict[str, Any]], None],
) -> None:
    """Client rejects responses with wrong field types or non-finite numbers."""
    payload = _valid_response(episode_id=1, step_index=0)
    mutator(payload)
    encoded = json.dumps(payload, allow_nan=True).encode("utf-8")

    with (
        _OneShotResponder(lambda _req: encoded) as responder,
        UnityBridge(BridgeConfig(port=responder.port, timeout_seconds=1.0)) as bridge,
        pytest.raises(BridgeProtocolError),
    ):
        bridge.reset(seed=7)


@pytest.mark.parametrize("field", ["reward", "observation", "observation_version"])
def test_client_rejects_numeric_overflow_and_invalid_version_type(field: str) -> None:
    """Numeric overflow and wrong version types become protocol errors."""
    payload = _valid_response(episode_id=1, step_index=0)
    if field == "reward":
        payload["reward"] = 10 ** 1000
    elif field == "observation":
        payload["observation"][0] = 10 ** 1000
    else:
        payload["info"]["observation_version"] = 2.0
    encoded = json.dumps(payload).encode("utf-8")

    with (
        _OneShotResponder(lambda _req: encoded) as responder,
        UnityBridge(BridgeConfig(port=responder.port, timeout_seconds=1.0)) as bridge,
        pytest.raises(BridgeProtocolError),
    ):
        bridge.reset(seed=7)


def test_client_rejects_oversized_response_datagram() -> None:
    """A response exceeding max_datagram_bytes fails loudly with BridgeProtocolError."""
    oversized = _valid_response(episode_id=1, step_index=0)
    oversized["info"]["padding"] = "x" * 2048
    encoded = json.dumps(oversized).encode("utf-8")
    assert len(encoded) > 256

    with _OneShotResponder(lambda _req: encoded) as responder:
        config = BridgeConfig(
            port=responder.port, timeout_seconds=1.0, max_datagram_bytes=256
        )
        with UnityBridge(config) as bridge, pytest.raises(BridgeProtocolError):
            bridge.reset(seed=7)


def test_client_rejects_stale_and_duplicate_responses() -> None:
    """Stale or duplicate packets raise BridgeProtocolError without advancing step_index."""

    def handle(raw: bytes) -> bytes:
        req = json.loads(raw.decode("utf-8"))
        if req["reset"]:
            return json.dumps(_valid_response(episode_id=1, step_index=0)).encode("utf-8")
        # Return a duplicate of step 0 when client expects step 1.
        return json.dumps(_valid_response(episode_id=1, step_index=0)).encode("utf-8")

    with (
        _OneShotResponder(handle) as responder,
        UnityBridge(BridgeConfig(port=responder.port, timeout_seconds=1.0)) as bridge,
    ):
        bridge.reset(seed=7)
        assert bridge.step_index == 0
        with pytest.raises(BridgeProtocolError, match="step_index"):
            bridge.step([0.0] * ACTION_SIZE)
        assert bridge.step_index == 0


def test_client_surfaces_server_error_response() -> None:
    """Structured error replies from the server raise BridgeProtocolError immediately."""
    error_reply = json.dumps({"error": "stale request"}).encode("utf-8")
    with (
        _OneShotResponder(lambda _req: error_reply) as responder,
        UnityBridge(BridgeConfig(port=responder.port, timeout_seconds=1.0)) as bridge,
        pytest.raises(BridgeProtocolError, match="stale request"),
    ):
        bridge.reset(seed=7)


# ---------------------------------------------------------------------------
# Server path (MockUnityServer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_request",
    [
        b"\xff\xfe\xfd\x80",
        b"{not valid json",
        b"",
        b"null",
        b"123",
        b"[1, 2, 3]",
        b'"hello"',
    ],
    ids=[
        "invalid_utf8",
        "truncated_json",
        "empty_payload",
        "json_null",
        "json_number",
        "json_array",
        "json_string",
    ],
)
def test_server_handles_invalid_utf8_and_malformed_json_without_advancing(
    server: MockUnityServer, raw_request: bytes
) -> None:
    """Malformed datagrams return bounded error JSON and leave simulation untouched."""
    with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=1.0)) as bridge:
        bridge.reset(seed=7)
        before_pos = server.bridge.state.position.copy()
        before_step = server.bridge.step_index

        reply_bytes = _send_raw_udp(server.port, raw_request)
        assert len(reply_bytes) <= MAX_ERROR_RESPONSE_BYTES
        reply = json.loads(reply_bytes.decode("utf-8"))
        assert isinstance(reply, dict) and "error" in reply

        assert server.bridge.step_index == before_step
        np.testing.assert_array_equal(server.bridge.state.position, before_pos)
        assert server.thread.is_alive()

        # Subsequent valid step still succeeds.
        ok = bridge.step([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert ok["step_index"] == 1


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"reset": "false", "seed": 7, "episode_id": 1, "step_index": 0, "action": [0.0] * 8},
        {"reset": 1, "seed": 7, "episode_id": 1, "step_index": 0, "action": [0.0] * 8},
        {"reset": False, "seed": True, "episode_id": 1, "step_index": 0, "action": [0.0] * 8},
        {"reset": False, "seed": "7", "episode_id": 1, "step_index": 0, "action": [0.0] * 8},
        {"reset": False, "seed": 0, "episode_id": True, "step_index": 0, "action": [0.0] * 8},
        {"reset": False, "seed": 0, "episode_id": 1, "step_index": "0", "action": [0.0] * 8},
        {"reset": False, "seed": 0, "episode_id": 1, "step_index": 0, "action": "12345678"},
        {"reset": False, "seed": 0, "episode_id": 1, "step_index": 0, "action": [0.0, 0.0]},
        {"reset": False, "seed": 0, "episode_id": 1, "step_index": 0, "action": [True] * 8},
        {
            "reset": False,
            "seed": 0,
            "episode_id": 1,
            "step_index": 0,
            "action": [float("nan")] + [0.0] * 7,
        },
        {
            "reset": False,
            "seed": 0,
            "episode_id": 1,
            "step_index": 0,
            "action": [float("inf")] + [0.0] * 7,
        },
        {
            "reset": False,
            "seed": 0,
            "episode_id": 1,
            "step_index": 0,
            "action": [0.0] * 8,
            "has_arm_command": "yes",
            "arm_closed": True,
        },
        {
            "reset": False,
            "seed": 0,
            "episode_id": 1,
            "step_index": 0,
            "action": [0.0] * 8,
            "has_arm_command": True,
            "arm_closed": "true",
        },
        {"reset": False, "seed": 0, "episode_id": 1, "step_index": 0},
    ],
    ids=[
        "reset_str",
        "reset_int",
        "seed_bool",
        "seed_str",
        "episode_id_bool",
        "step_index_str",
        "action_str",
        "action_short",
        "action_bool_elems",
        "action_nan",
        "action_inf",
        "has_arm_command_str",
        "arm_closed_str",
        "missing_action",
    ],
)
def test_server_rejects_wrong_field_types_without_advancing(
    server: MockUnityServer, bad_payload: dict[str, Any]
) -> None:
    """Server rejects wrong field types and preserves simulation state."""
    with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=1.0)) as bridge:
        bridge.reset(seed=7)
        before_pos = server.bridge.state.position.copy()
        before_step = server.bridge.step_index

        raw = json.dumps(bad_payload, allow_nan=True).encode("utf-8")
        reply_bytes = _send_raw_udp(server.port, raw)
        assert len(reply_bytes) <= MAX_ERROR_RESPONSE_BYTES
        reply = json.loads(reply_bytes.decode("utf-8"))
        assert "error" in reply

        assert server.bridge.step_index == before_step
        np.testing.assert_array_equal(server.bridge.state.position, before_pos)
        assert server.thread.is_alive()

        ok = bridge.step([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert ok["step_index"] == 1


def test_server_rejects_numeric_overflow_without_crashing(
    server: MockUnityServer,
) -> None:
    """Oversized numeric values return an error without killing the server."""
    with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=1.0)) as bridge:
        bridge.reset(seed=7)
        before_pos = server.bridge.state.position.copy()
        payload = _valid_request(episode_id=1, step_index=0)
        payload["action"] = [10 ** 1000] + [0.0] * 7
        reply_bytes = _send_raw_udp(server.port, json.dumps(payload).encode("utf-8"))
        reply = json.loads(reply_bytes.decode("utf-8"))
        assert "finite" in reply["error"]
        assert server.bridge.step_index == 0
        np.testing.assert_array_equal(server.bridge.state.position, before_pos)
        assert server.thread.is_alive()

        ok = bridge.step([0.5] + [0.0] * 7)
        assert ok["step_index"] == 1


def test_server_rejects_oversized_datagram_without_crashing() -> None:
    """Oversized requests return a bounded error and leave the server healthy."""
    instance = MockUnityServer(free_port(), MockUnityBridge(seed=7), max_datagram_bytes=512)
    instance.start()
    try:
        with UnityBridge(BridgeConfig(port=instance.port, timeout_seconds=1.0)) as bridge:
            bridge.reset(seed=7)
            oversized = _valid_request(episode_id=1, step_index=0)
            oversized["padding"] = "A" * 1024
            raw = json.dumps(oversized).encode("utf-8")
            assert len(raw) > 512

            reply_bytes = _send_raw_udp(instance.port, raw)
            assert len(reply_bytes) <= MAX_ERROR_RESPONSE_BYTES
            reply = json.loads(reply_bytes.decode("utf-8"))
            assert "oversized" in reply["error"]
            assert instance.bridge.step_index == 0
            assert instance.thread.is_alive()

            ok = bridge.step([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            assert ok["step_index"] == 1
    finally:
        instance.stop()


def test_server_handles_near_max_udp_datagram(server: MockUnityServer) -> None:
    """A large UDP payload (64 KiB on Linux, 8 KiB fallback on macOS) does not crash."""
    with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=1.0)) as bridge:
        bridge.reset(seed=7)
        try:
            reply_bytes = _send_raw_udp(server.port, b"{" + b" " * 64000)
        except OSError as exc:
            if exc.errno != errno.EMSGSIZE:
                raise
            # macOS defaults net.inet.udp.maxdgram to 9216 bytes.
            reply_bytes = _send_raw_udp(server.port, b"{" + b" " * 8192)
        assert len(reply_bytes) <= MAX_ERROR_RESPONSE_BYTES
        reply = json.loads(reply_bytes.decode("utf-8"))
        assert "error" in reply
        assert server.bridge.step_index == 0

        ok = bridge.step([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert ok["step_index"] == 1


@pytest.mark.parametrize("episode_id", [0, 1])
def test_server_rejects_duplicate_and_stale_resets(
    server: MockUnityServer, episode_id: int
) -> None:
    """Duplicate and stale reset packets cannot advance the episode."""
    with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=1.0)) as bridge:
        bridge.reset(seed=7)
        before_episode = server.bridge.episode_id
        before_pos = server.bridge.state.position.copy()
        raw = json.dumps(
            _valid_request(episode_id=episode_id, step_index=0, reset=True)
        ).encode("utf-8")
        reply = json.loads(_send_raw_udp(server.port, raw).decode("utf-8"))
        assert "stale" in reply["error"]
        assert server.bridge.episode_id == before_episode
        assert server.bridge.step_index == 0
        np.testing.assert_array_equal(server.bridge.state.position, before_pos)
        assert server.thread.is_alive()

        ok = bridge.step([0.5] + [0.0] * 7)
        assert ok["step_index"] == 1


def test_server_rejects_duplicate_and_stale_requests(server: MockUnityServer) -> None:
    """Duplicate and stale step packets return error JSON without advancing simulation."""
    with UnityBridge(BridgeConfig(port=server.port, timeout_seconds=1.0)) as bridge:
        bridge.reset(seed=7)
        step1 = bridge.step([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert step1["step_index"] == 1
        pos_after_step1 = server.bridge.state.position.copy()

        # Duplicate packet for step_index=0 when server is at step_index=1.
        duplicate = json.dumps(_valid_request(episode_id=1, step_index=0)).encode("utf-8")
        dup_reply = json.loads(_send_raw_udp(server.port, duplicate).decode("utf-8"))
        assert "stale" in dup_reply["error"]
        assert server.bridge.step_index == 1
        np.testing.assert_array_equal(server.bridge.state.position, pos_after_step1)

        # Stale episode_id=0 packet when server is at episode_id=1.
        stale_ep = json.dumps(_valid_request(episode_id=0, step_index=1)).encode("utf-8")
        stale_reply = json.loads(_send_raw_udp(server.port, stale_ep).decode("utf-8"))
        assert "stale" in stale_reply["error"]
        assert server.bridge.step_index == 1
        np.testing.assert_array_equal(server.bridge.state.position, pos_after_step1)

        # Valid next step still advances normally.
        step2 = bridge.step([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        assert step2["step_index"] == 2
