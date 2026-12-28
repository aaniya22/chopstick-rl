# Environment performance

## Reproduce

```bash
uv run --project python python scripts/benchmark_env.py
```

Add `--output experiments/results/benchmarks/result.json` to keep the results with machine and package versions. That folder is ignored by git. With Unity in Play mode, add `--unity --port <port>` to time the live bridge.

## Baseline

One run with the defaults (5000 steps, 200 resets) on Windows 11, AMD64 Family 25 Model 80, 16 logical CPUs, Python 3.12.14, NumPy 2.4.6, Gymnasium 1.4.0. Latencies are in microseconds.

| Case | Mean | p50 | p95 | p99 | Steps/s |
|---|---|---|---|---|---|
| Mock reset, continuous | 348.3 | 299.2 | 555.6 | 748.3 | |
| Mock step, continuous | 1002.2 | 917.4 | 1463.2 | 1811.3 | 998 |
| UDP mock reset, continuous | 1054.8 | 1047.7 | 1226.9 | 1362.7 | |
| UDP mock step, continuous | 1518.9 | 1476.4 | 2030.1 | 2390.0 | 658 |
| Mock reset, discrete | 645.5 | 495.7 | 616.1 | 1048.1 | |
| Mock step, discrete | 1058.6 | 1074.6 | 1489.7 | 1738.7 | 945 |
| UDP mock reset, discrete | 1118.3 | 1117.8 | 1384.7 | 1511.5 | |
| UDP mock step, discrete | 1566.0 | 1503.6 | 2101.8 | 2362.9 | 639 |
| JSON encode | 48.7 | 35.7 | 92.9 | 170.3 | |
| JSON decode | 40.4 | 28.9 | 78.2 | 147.1 | |

## What the numbers mean

- **Mock** runs the Python reference dynamics in process. It measures the wrapper and mock, not Unity.
- **UDP mock** adds the socket round trip, JSON and response validation on one machine. It does not include a real network.
- **Unity** numbers are only produced with `--unity`. None are recorded here.
- Rates count time inside `step()` only, so they exclude the policy and learning updates. Training is slower.
- Results vary with hardware, power mode and background load. Compare runs from the same machine.

## CI guard

`python/tests/unit/test_benchmark_env.py` divides the median mock step time by a small JSON workload timed on the same machine, and fails above a ratio of 35. It catches severe slowdowns, not small regressions, and does not time UDP or Unity against a limit.