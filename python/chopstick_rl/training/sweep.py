"""Run an explicit hyperparameter grid through the shared trainer.

Example:
    python -m chopstick_rl.training.sweep --algorithm ppo --config configs/ppo.yaml \
        --grid grid.yaml --output-dir ../experiments/results/ppo_sweep --dry-run

The grid is YAML with lists of values for algorithm hyperparameters::

    algorithm:
      learning_rate: [0.0003, 0.001]
      gamma: [0.99, 0.999]

Every run is planned and validated before the first one starts. Runs execute one
after another, each in its own process with a time limit, and failed runs stay in
the results.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import yaml

from chopstick_rl.environment.chopstick_env import DISCRETE_ACTIONS
from chopstick_rl.environment.unity_bridge import OBSERVATION_SIZE
from chopstick_rl.evaluation.metrics import load_episodes, summarize
from chopstick_rl.training.config import load_config, validate_config
from chopstick_rl.training.train import (
    AGENTS,
    config_hash,
    make_agent,
    validate_agent_environment,
)
from chopstick_rl.utilities.artifacts import atomic_write, resolve_root

MANIFEST_FILE = "sweep_manifest.json"
DEFAULT_RUN_TIMEOUT = 24 * 60 * 60.0


def load_grid(path: str | Path, algorithm: str) -> dict[str, list[Any]]:
    """Read the grid, rejecting keys the algorithm would silently ignore."""
    grid = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(grid, dict) or set(grid) != {"algorithm"}:
        raise ValueError(f"{path}: expected a single top-level 'algorithm' mapping")
    parameters = grid["algorithm"]
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError(f"{path}: 'algorithm' must map hyperparameters to lists")
    known = sys.modules[AGENTS[algorithm].__module__].DEFAULTS
    for key, values in parameters.items():
        if key not in known:
            raise ValueError(f"{path}: {algorithm} does not use algorithm.{key}")
        if not isinstance(values, list) or not values:
            raise ValueError(f"{path}: algorithm.{key} must be a non-empty list")
    # Sorted so that reordering the file does not move seeds between configs.
    return {key: parameters[key] for key in sorted(parameters)}


def plan_sweep(args: argparse.Namespace) -> dict[str, Any]:
    """Expand and validate every run without creating files or environments."""
    grid = load_grid(args.grid, args.algorithm)
    base = load_config(args.config)
    for flag, key, value in (
        ("--episodes", "episodes", args.episodes),
        ("--max-steps", "max_steps", args.max_steps),
    ):
        if value is not None:
            if value <= 0:
                raise ValueError(f"{flag} must be positive")
            if key in grid:
                raise ValueError(f"{flag} conflicts with algorithm.{key} in the grid")
    if args.episodes is not None:
        base["experiment"]["episodes"] = args.episodes
    if args.max_steps is not None:
        base.setdefault("algorithm", {})["max_steps"] = args.max_steps
    episodes = int(base["experiment"]["episodes"])
    if args.replicates <= 0:
        raise ValueError("--replicates must be positive")
    if not (math.isfinite(args.run_timeout) and args.run_timeout > 0):
        raise ValueError("--run-timeout must be a positive number of seconds")

    points: list[dict[str, Any]] = []
    configs: list[dict[str, Any]] = []
    for values in itertools.product(*grid.values()):
        parameters = dict(zip(grid, values, strict=True))
        config = deepcopy(base)
        config.setdefault("algorithm", {}).update(parameters)
        validate_config(config, str(args.grid))
        if config in configs:
            raise ValueError(f"duplicate configuration in grid: {parameters}")
        # Builds the networks only, to catch bad values before anything is trained.
        agent = make_agent(args.algorithm, OBSERVATION_SIZE, deepcopy(config), args.device)
        control_mode = config["environment"]["control_mode"]
        action_space = SimpleNamespace(
            n=DISCRETE_ACTIONS if control_mode == "discrete" else None
        )
        validate_agent_environment(
            args.algorithm,
            agent,
            SimpleNamespace(control_mode=control_mode, action_space=action_space),
        )
        configs.append(config)
        points.append(parameters)

    run_count = len(configs) * args.replicates
    # Episode i of a run uses seed + i, so each run owns a block of `episodes` seeds.
    last_seed = args.base_seed + run_count * episodes - 1
    if args.base_seed < 0 or last_seed >= 2**32:
        raise ValueError(f"seeds {args.base_seed}..{last_seed} must stay within 0..2**32-1")

    output = resolve_root(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"{output} is not empty; a sweep never overwrites earlier results")

    runs: list[dict[str, Any]] = []
    for config_index, (parameters, config) in enumerate(zip(points, configs, strict=True)):
        for replicate in range(args.replicates):
            seed = args.base_seed + len(runs) * episodes
            resolved = deepcopy(config)
            resolved["experiment"]["seed"] = seed
            name = f"config{config_index:03d}_rep{replicate:02d}"
            runs.append(
                {
                    "run": name,
                    "config_index": config_index,
                    "replicate": replicate,
                    "parameters": parameters,
                    "seed": seed,
                    "last_seed": seed + episodes - 1,
                    "output_dir": str(output / name),
                    "config_hash": config_hash(resolved),
                    "config": resolved,
                    "status": "planned",
                }
            )
    return {
        "algorithm": args.algorithm,
        "base_config": str(args.config),
        "grid": grid,
        "base_seed": args.base_seed,
        "replicates": args.replicates,
        "episodes_per_run": episodes,
        "use_mock": bool(args.use_mock),
        "device": args.device,
        "run_timeout_seconds": args.run_timeout,
        "output_dir": str(output),
        "runs": runs,
    }


def _write_json(path: Path, value: Any) -> None:
    with atomic_write(path) as temporary:
        temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _write_run_manifest(plan: dict[str, Any], entry: dict[str, Any]) -> None:
    shared = {key: value for key, value in plan.items() if key != "runs"}
    _write_json(Path(entry["output_dir"]) / "sweep_run.json", {**shared, **entry})


def _train(plan: dict[str, Any], entry: dict[str, Any]) -> int:
    """Train one planned run in a child process, logging to its directory."""
    directory = Path(entry["output_dir"])
    config_path = directory / "sweep_config.yaml"
    with atomic_write(config_path) as temporary:
        temporary.write_text(
            yaml.safe_dump(entry["config"], sort_keys=False), encoding="utf-8"
        )
    command = [
        sys.executable,
        "-m",
        "chopstick_rl.training.train",
        "--algorithm",
        plan["algorithm"],
        "--config",
        str(config_path),
        "--seed",
        str(entry["seed"]),
        "--output-dir",
        str(directory),
        "--device",
        plan["device"],
    ]
    if plan["use_mock"]:
        command.append("--use-mock")
    with (directory / "train.log").open("x", encoding="utf-8") as log:
        # On timeout, run() kills the trainer before raising TimeoutExpired.
        finished = subprocess.run(
            command,
            check=False,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=plan["run_timeout_seconds"],
        )
    return finished.returncode


def write_results(plan: dict[str, Any]) -> None:
    """Tabulate every run and aggregate each configuration over its replicates."""
    output = Path(plan["output_dir"])
    run_rows: list[dict[str, Any]] = []
    for entry in plan["runs"]:
        row = {
            key: entry[key]
            for key in ("run", "config_index", "replicate", "seed", "status", "config_hash")
        }
        row.update({key: json.dumps(value) for key, value in entry["parameters"].items()})
        row["error"] = entry.get("error", "")
        if entry["status"] == "completed":
            summary_path = Path(entry["output_dir"]) / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            for key in ("real_env_steps", "mean_reward", "success_rate"):
                row[key] = summary[key]
        run_rows.append(row)

    config_rows: list[dict[str, Any]] = []
    for index, group in itertools.groupby(plan["runs"], key=lambda item: item["config_index"]):
        entries = list(group)
        completed = [item for item in entries if item["status"] == "completed"]
        row = {
            "config_index": index,
            **{key: json.dumps(value) for key, value in entries[0]["parameters"].items()},
            "planned_runs": len(entries),
            "completed_runs": len(completed),
            "failed_runs": sum(item["status"] == "failed" for item in entries),
        }
        if completed:
            # One configuration at a time: comparing all runs at once would pool
            # different hyperparameters as if they were seeds of one algorithm.
            episodes = load_episodes([item["output_dir"] for item in completed])
            statistics = summarize(episodes).iloc[0].to_dict()
            statistics.pop("algorithm")
            row.update(statistics)
        config_rows.append(row)

    for name, rows in (("sweep_runs.csv", run_rows), ("sweep_summary.csv", config_rows)):
        with atomic_write(output / name) as temporary:
            pd.DataFrame(rows).to_csv(temporary, index=False)


def run_sweep(plan: dict[str, Any]) -> int:
    """Execute every planned run and return the number that failed."""
    output = Path(plan["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    for entry in plan["runs"]:
        Path(entry["output_dir"]).mkdir()
        _write_run_manifest(plan, entry)
    _write_json(output / MANIFEST_FILE, plan)
    try:
        for entry in plan["runs"]:
            entry["status"] = "running"
            _write_json(output / MANIFEST_FILE, plan)
            try:
                code = _train(plan, entry)
            except subprocess.TimeoutExpired:
                code = None
                entry["error"] = f"timed out after {plan['run_timeout_seconds']:g} s"
            except Exception as error:  # noqa: BLE001 - one run must not end the sweep
                code = None
                entry["error"] = f"{type(error).__name__}: {error}"
            entry["status"] = "completed" if code == 0 else "failed"
            entry["exit_code"] = code
            _write_run_manifest(plan, entry)
            _write_json(output / MANIFEST_FILE, plan)
            reason = f" ({entry['error']})" if "error" in entry else ""
            print(f"{entry['run']}: {entry['status']}{reason}", flush=True)
    finally:
        for entry in plan["runs"]:
            if entry["status"] == "running":
                entry["status"] = "interrupted"
                _write_run_manifest(plan, entry)
        _write_json(output / MANIFEST_FILE, plan)
        write_results(plan)
    return sum(entry["status"] == "failed" for entry in plan["runs"])


def build_parser() -> argparse.ArgumentParser:
    """Define the sweep CLI."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--algorithm", required=True, choices=sorted(AGENTS))
    parser.add_argument("--config", required=True, help="algorithm YAML the grid overrides")
    parser.add_argument("--grid", required=True, help="YAML grid of hyperparameter lists")
    parser.add_argument("--output-dir", required=True, help="new or empty sweep directory")
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--replicates", type=int, default=1, help="seeds per configuration")
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument(
        "--run-timeout",
        type=float,
        default=DEFAULT_RUN_TIMEOUT,
        help="seconds before a run is killed and marked failed (default: 24 h)",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--use-mock", action="store_true", help="smoke tests only")
    parser.add_argument(
        "--dry-run", action="store_true", help="print the validated plan and write nothing"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; exits 1 if any run failed."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        plan = plan_sweep(args)
    except (OSError, RuntimeError, TypeError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    return 1 if run_sweep(plan) else 0


if __name__ == "__main__":
    raise SystemExit(main())
