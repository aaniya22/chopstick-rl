"""Measure latency and throughput of the environment loop.

Usage:
    uv run --project python python scripts/benchmark_env.py [--unity] [--output FILE]
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import (
    MockUnityBridge,
    MockUnityServer,
    free_port,
)
from chopstick_rl.environment.unity_bridge import BridgeConfig, UnityBridge

SEED = 0


def summarize(samples: list[float]) -> dict[str, float]:
    """Latency statistics in microseconds from samples in seconds."""
    values = np.asarray(samples) * 1e6
    p50, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "mean_us": float(values.mean()),
        "p50_us": float(p50),
        "p95_us": float(p95),
        "p99_us": float(p99),
    }


def timed(call: Callable[[], Any]) -> tuple[float, Any]:
    start = time.perf_counter()
    result = call()
    return time.perf_counter() - start, result


def bench_env(bridge: Any, mode: str, steps: int, resets: int) -> dict[str, Any]:
    """Time reset() and step() through the Gymnasium wrapper."""
    env = ChopstickEnv(
        config={"environment": {"control_mode": mode}}, bridge=bridge
    )
    env.action_space.seed(SEED)
    try:
        reset_times = [timed(lambda: env.reset(seed=SEED))[0] for _ in range(resets)]
        step_times = []
        for _ in range(steps):
            action = env.action_space.sample()
            elapsed, result = timed(partial(env.step, action))
            step_times.append(elapsed)
            if result[2] or result[3]:
                env.reset(seed=SEED)
    finally:
        env.close()
    return {
        "reset": summarize(reset_times),
        "step": summarize(step_times),
        "steps_per_second": len(step_times) / sum(step_times),
    }


def bench_serialization(samples: int) -> dict[str, Any]:
    """Time JSON encoding and decoding of one step response."""
    response = MockUnityBridge(seed=SEED).step([0.0] * 8)
    encode_times, decode_times = [], []
    for _ in range(samples):
        elapsed, data = timed(
            lambda: json.dumps(response, separators=(",", ":")).encode("utf-8")
        )
        encode_times.append(elapsed)
        decode_times.append(timed(partial(json.loads, data))[0])
    return {
        "bytes": len(data),
        "encode": summarize(encode_times),
        "decode": summarize(decode_times),
    }


def metadata() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "packages": {
            name: version(name) for name in ("chopstick-rl", "numpy", "gymnasium")
        },
    }


def run(steps: int, resets: int, unity: BridgeConfig | None = None) -> dict[str, Any]:
    """Benchmark the in-process mock, the UDP mock and optionally live Unity."""
    results: dict[str, Any] = {
        "metadata": metadata(),
        "steps": steps,
        "resets": resets,
        "serialization": bench_serialization(steps),
    }
    for mode in ("continuous", "discrete"):
        mock = MockUnityBridge(seed=SEED, max_steps=steps + 1)
        results[f"mock_{mode}"] = bench_env(mock, mode, steps, resets)

        server = MockUnityServer(free_port(), MockUnityBridge(max_steps=steps + 1))
        server.start()
        try:
            client = UnityBridge(BridgeConfig(port=server.port, timeout_seconds=5.0))
            results[f"udp_mock_{mode}"] = bench_env(client, mode, steps, resets)
        finally:
            server.stop()

        if unity is not None:
            results[f"unity_{mode}"] = bench_env(
                UnityBridge(unity), mode, steps, resets
            )
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--resets", type=int, default=200)
    parser.add_argument("--unity", action="store_true", help="also time live Unity")
    parser.add_argument("--port", type=int, default=55001, help="Unity UDP port")
    parser.add_argument("--output", type=Path, help="also write the results as JSON")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.resets < 1:
        parser.error("--steps and --resets must be positive")

    unity = BridgeConfig(port=args.port) if args.unity else None
    results = run(args.steps, args.resets, unity)

    print(json.dumps(results["metadata"]))
    print(f"{'case':<28}{'mean':>9}{'p50':>9}{'p95':>9}{'p99':>9}{'per s':>10}")
    for name, result in results.items():
        if name.startswith(("mock_", "udp_mock_", "unity_")):
            for call in ("reset", "step"):
                stats = result[call]
                rate = f"{result['steps_per_second']:>10.0f}" if call == "step" else ""
                print(
                    f"{name + ' ' + call:<28}"
                    + "".join(f"{value:>9.1f}" for value in stats.values())
                    + rate
                )
    for call in ("encode", "decode"):
        stats = results["serialization"][call]
        print(
            f"{'json ' + call:<28}"
            + "".join(f"{value:>9.1f}" for value in stats.values())
        )
    print("Latencies are in microseconds.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())