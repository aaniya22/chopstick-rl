"""Exit codes and structured log records of the CLIs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from chopstick_rl.environment.mock_unity import MockUnityBridge
from chopstick_rl.errors import BridgeTimeoutError
from chopstick_rl.evaluation.compare import main as compare_main
from chopstick_rl.training.train import main

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "ppo.yaml"


def train_args(output: Path, *extra: str) -> list[str]:
    return [
        "--algorithm", "ppo", "--config", str(CONFIG), "--use-mock",
        "--episodes", "1", "--max-steps", "8", "--output-dir", str(output),
        "--json-logs", *extra,
    ]


def read_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_episode_record_is_structured(tmp_path: Path) -> None:
    assert main(train_args(tmp_path, "--seed", "7")) == 0
    record = read_log(tmp_path / "run.log")[0]
    assert record["level"] == "INFO"
    assert record["algorithm"] == "ppo"
    assert record["seed"] == 7
    assert record["episode"] == 0
    assert record["run_dir"] == str(tmp_path.resolve())
    assert {"episode_id", "step_index", "reward", "success"} <= record.keys()


@pytest.mark.parametrize(
    ("extra", "exit_code", "error_code"),
    [
        (["--episodes", "0"], 2, "E_USAGE"),
        (["--config", "missing.yaml"], 3, "E_CONFIG_INVALID"),
        (["--eval"], 6, "E_IO"),
    ],
)
def test_exit_codes(
    tmp_path: Path, extra: list[str], exit_code: int, error_code: str
) -> None:
    assert main(train_args(tmp_path, *extra)) == exit_code
    assert read_log(tmp_path / "run.log")[-1]["error_code"] == error_code


def test_corrupt_checkpoint(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoints" / "latest.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"not a checkpoint")
    assert main(train_args(tmp_path, "--eval")) == 3
    assert read_log(tmp_path / "run.log")[-1]["error_code"] == "E_CHECKPOINT_INCOMPATIBLE"


@pytest.mark.parametrize(
    ("error", "exit_code", "error_code"),
    [
        (BridgeTimeoutError("no reply"), 4, "E_BRIDGE_TIMEOUT"),
        (RuntimeError("diverged"), 5, "E_TRAINING"),
    ],
)
def test_failed_step_is_identified(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    exit_code: int,
    error_code: str,
) -> None:
    original = MockUnityBridge.step

    def fail_on_fourth_step(self, action):
        if self.step_index == 3:
            raise error
        return original(self, action)

    monkeypatch.setattr(MockUnityBridge, "step", fail_on_fourth_step)
    assert main(train_args(tmp_path)) == exit_code
    record = read_log(tmp_path / "run.log")[-1]
    assert record["error_code"] == error_code
    assert record["step_index"] == 3
    assert record["episode"] == 0
    assert "Traceback" in record["exception"]


def test_compare_missing_run(tmp_path: Path) -> None:
    arguments = ["--runs", str(tmp_path / "absent"), "--output-dir", str(tmp_path)]
    assert compare_main(arguments) == 6