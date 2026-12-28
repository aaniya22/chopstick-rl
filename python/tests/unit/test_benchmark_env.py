"""Smoke test and coarse regression guard for scripts/benchmark_env.py."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from chopstick_rl.environment.mock_unity import MockUnityBridge

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))

import benchmark_env

# Mock step time divided by a fixed workload, so the limit follows machine speed.
MAX_STEP_RATIO = 35.0


def calibration_seconds() -> float:
    """Median time of a small fixed JSON workload on this machine."""
    payload = {"values": [0.5] * 100}
    samples = [
        benchmark_env.timed(lambda: json.loads(json.dumps(payload)))[0]
        for _ in range(200)
    ]
    return sorted(samples)[len(samples) // 2]


def step_ratio(bridge: Any) -> float:
    result = benchmark_env.bench_env(bridge, "continuous", steps=200, resets=1)
    return result["step"]["p50_us"] / 1e6 / calibration_seconds()


def test_reports_every_case(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    arguments = ["--steps", "20", "--resets", "2", "--output", str(output)]
    assert benchmark_env.main(arguments) == 0
    results = json.loads(output.read_text(encoding="utf-8"))
    for case in ("mock", "udp_mock"):
        for mode in ("continuous", "discrete"):
            assert results[f"{case}_{mode}"]["steps_per_second"] > 0
    assert results["serialization"]["bytes"] > 0
    assert results["metadata"]["python"]


def test_mock_step_is_not_pathologically_slow() -> None:
    assert step_ratio(MockUnityBridge(max_steps=1000)) < MAX_STEP_RATIO


def test_guard_catches_a_ten_times_slowdown() -> None:
    class SlowBridge(MockUnityBridge):
        def step(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            start = time.perf_counter()
            response = super().step(*args, **kwargs)
            end = start + (time.perf_counter() - start) * 10
            while time.perf_counter() < end:
                pass
            return response

    assert step_ratio(SlowBridge(max_steps=1000)) > MAX_STEP_RATIO