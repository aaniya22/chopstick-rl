"""Sweep planning, validation and failure retention."""

from __future__ import annotations

import json
import subprocess
import sys

import pandas as pd
import pytest
from chopstick_rl.training import sweep

GRID = "algorithm:\n  learning_rate: [0.001, 0.0003]\n  gamma: [0.99]\n"


def _arguments(tmp_path, grid=GRID, extra=()):
    grid_path = tmp_path / "grid.yaml"
    grid_path.write_text(grid, encoding="utf-8")
    return [
        "--algorithm", "reinforce",
        "--config", "configs/reinforce.yaml",
        "--grid", str(grid_path),
        "--output-dir", str(tmp_path / "sweep"),
        "--episodes", "2",
        "--max-steps", "3",
        "--use-mock",
        *extra,
    ]  # fmt: skip


def _plan(tmp_path, grid=GRID, extra=()):
    return sweep.plan_sweep(sweep.build_parser().parse_args(_arguments(tmp_path, grid, extra)))


def test_dry_run_lists_every_run_and_writes_nothing(tmp_path, capsys):
    arguments = _arguments(tmp_path, extra=["--replicates", "2", "--dry-run"])

    assert sweep.main(arguments) == 0

    runs = json.loads(capsys.readouterr().out)["runs"]
    assert [(run["seed"], run["last_seed"]) for run in runs] == [
        (1000, 1001), (1002, 1003), (1004, 1005), (1006, 1007),
    ]  # fmt: skip
    assert [run["parameters"]["learning_rate"] for run in runs] == [0.001, 0.001, 0.0003, 0.0003]
    assert len({run["output_dir"] for run in runs}) == 4
    assert all(run["config"]["algorithm"]["gamma"] == 0.99 for run in runs)
    assert not (tmp_path / "sweep").exists()


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ("algorithm:\n  gamma: [1, 1.0]\n", "duplicate configuration"),
        ("algorithm:\n  gamma: [0.9, 2.0]\n", r"value in \[0, 1\]"),
        ("algorithm:\n  epsilon_start: [1.0]\n", "does not use"),
        ("algorithm:\n  gamma: 0.9\n", "non-empty list"),
        ("algorithm:\n  max_steps: [5]\n", "conflicts"),
        ("physics:\n  gravity: [-9.0]\n", "top-level 'algorithm'"),
    ],
)
def test_invalid_grids_are_rejected(tmp_path, grid, message):
    with pytest.raises(ValueError, match=message):
        _plan(tmp_path, grid)


def test_used_output_directory_is_rejected(tmp_path):
    (tmp_path / "sweep").mkdir()
    (tmp_path / "sweep" / "config000_rep00").mkdir()

    with pytest.raises(ValueError, match="not empty"):
        _plan(tmp_path)


def test_failed_runs_are_retained(tmp_path, monkeypatch):
    train = sweep._train

    def fail_first(plan, entry):
        return 1 if entry["config_index"] == 0 else train(plan, entry)

    monkeypatch.setattr(sweep, "_train", fail_first)
    output = tmp_path / "sweep"

    assert sweep.main(_arguments(tmp_path)) == 1

    manifest = json.loads((output / sweep.MANIFEST_FILE).read_text(encoding="utf-8"))
    assert [run["status"] for run in manifest["runs"]] == ["failed", "completed"]
    runs = pd.read_csv(output / "sweep_runs.csv")
    assert runs["status"].tolist() == ["failed", "completed"]
    summary = pd.read_csv(output / "sweep_summary.csv")
    assert summary["failed_runs"].tolist() == [1, 0]
    assert summary["completed_runs"].tolist() == [0, 1]
    completed = manifest["runs"][1]
    run_manifest = json.loads(
        (output / completed["run"] / "sweep_run.json").read_text(encoding="utf-8")
    )
    assert run_manifest["grid"] == {"gamma": [0.99], "learning_rate": [0.001, 0.0003]}
    metadata = json.loads(
        (output / completed["run"] / "run_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["config_hash"] == completed["config_hash"]
    assert metadata["seed"] == completed["seed"] == 1002


def _statuses_and_errors(output):
    manifest = json.loads((output / sweep.MANIFEST_FILE).read_text(encoding="utf-8"))
    return [(run["status"], run.get("error")) for run in manifest["runs"]]


def test_exception_in_one_run_does_not_stop_the_sweep(tmp_path, monkeypatch):
    train = sweep._train

    def raise_first(plan, entry):
        if entry["config_index"] == 0:
            raise RuntimeError("boom")
        return train(plan, entry)

    monkeypatch.setattr(sweep, "_train", raise_first)
    output = tmp_path / "sweep"

    assert sweep.main(_arguments(tmp_path)) == 1

    assert _statuses_and_errors(output) == [
        ("failed", "RuntimeError: boom"),
        ("completed", None),
    ]
    runs = pd.read_csv(output / "sweep_runs.csv")
    assert runs["error"].tolist()[0] == "RuntimeError: boom"
    assert pd.read_csv(output / "sweep_summary.csv")["failed_runs"].tolist() == [1, 0]


def test_hung_run_is_killed_and_the_sweep_continues(tmp_path, monkeypatch):
    run = subprocess.run

    def hang_first(command, **kwargs):
        if any("config000" in part for part in command):
            assert kwargs["timeout"] == 300
            hung = [sys.executable, "-c", "import time; time.sleep(600)"]
            return run(hung, **{**kwargs, "timeout": 0.5})
        return run(command, **kwargs)

    monkeypatch.setattr(sweep.subprocess, "run", hang_first)
    output = tmp_path / "sweep"

    assert sweep.main(_arguments(tmp_path, extra=["--run-timeout", "300"])) == 1

    assert _statuses_and_errors(output) == [
        ("failed", "timed out after 300 s"),
        ("completed", None),
    ]


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_invalid_run_timeout_is_rejected(tmp_path, value):
    with pytest.raises(ValueError, match="run-timeout"):
        _plan(tmp_path, extra=[f"--run-timeout={value}"])
