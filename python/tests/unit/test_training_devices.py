"""Device selection coverage that runs on CPU-only machines."""

import json
from pathlib import Path
from unittest.mock import ANY, patch

import pytest
import torch
from chopstick_rl.training.train import AGENTS, build_parser, make_agent, run


def test_cpu_device_is_used_by_agent() -> None:
    agent = make_agent("ppo", 36, {"algorithm": {"hidden_sizes": (8, 8)}}, "cpu")

    assert agent.device == torch.device("cpu")


@pytest.mark.parametrize("device", ["cuda", "xpu"])
def test_unavailable_accelerator_is_rejected_before_agent_creation(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    accelerator = getattr(torch, device, None)
    if accelerator is not None:
        monkeypatch.setattr(accelerator, "is_available", lambda: False)

    def unexpected_agent(*args, **kwargs):
        pytest.fail("An unavailable device should be rejected before creating the agent")

    monkeypatch.setitem(AGENTS, "ppo", unexpected_agent)

    with pytest.raises(RuntimeError, match=rf"--device {device} requested"):
        make_agent("ppo", 36, {}, device)


def test_missing_xpu_module_is_rejected_before_agent_creation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delattr(torch, "xpu", raising=False)

    def unexpected_agent(*args, **kwargs):
        pytest.fail("A missing XPU module should be rejected before creating the agent")

    monkeypatch.setitem(AGENTS, "ppo", unexpected_agent)

    with pytest.raises(RuntimeError, match="--device xpu requested.*not installed"):
        make_agent("ppo", 36, {}, "xpu")


def test_cpu_device_metadata_and_checkpoint_round_trip(tmp_path: Path) -> None:
    config = Path(__file__).resolve().parents[2] / "configs" / "ppo.yaml"
    parser = build_parser()
    args = [
        "--algorithm",
        "ppo",
        "--config",
        str(config),
        "--use-mock",
        "--episodes",
        "1",
        "--max-steps",
        "4",
        "--device",
        "cpu",
        "--output-dir",
        str(tmp_path),
    ]
    checkpoint = tmp_path / "checkpoints" / "latest.pt"
    metadata_file = tmp_path / "run_metadata.json"

    trained = run(parser.parse_args(args))
    assert trained["agent_total_steps"] == 4
    assert checkpoint.is_file()

    def assert_cpu_metadata(mode: str) -> None:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        assert metadata["device_requested"] == "cpu"
        assert metadata["device_resolved"] == "cpu"
        assert metadata["mode"] == mode

    assert_cpu_metadata("train")

    with patch.object(torch, "load", wraps=torch.load) as load:
        evaluated = run(parser.parse_args([*args, "--eval"]))
    load.assert_any_call(checkpoint, map_location=torch.device("cpu"), weights_only=ANY)
    assert evaluated["checkpoint_total_steps"] == trained["agent_total_steps"]
    assert_cpu_metadata("eval")

    with patch.object(torch, "load", wraps=torch.load) as load:
        resumed = run(parser.parse_args([*args, "--resume"]))
    load.assert_any_call(checkpoint, map_location=torch.device("cpu"), weights_only=ANY)
    assert resumed["agent_total_steps"] == trained["agent_total_steps"] + 4
    assert_cpu_metadata("train")
