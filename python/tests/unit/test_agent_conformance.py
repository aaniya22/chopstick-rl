"""Shared contract that every learning agent must satisfy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from chopstick_rl.algorithms.base import BaseAgent
from chopstick_rl.algorithms.common import set_seed
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import MockUnityBridge
from chopstick_rl.training.config import CONFIG_DIR, load_config
from chopstick_rl.training.train import AGENTS, validate_agent_environment

SMALL: dict[str, dict[str, Any]] = {
    "dqn": {"batch_size": 4},
    "reinforce": {},
    "grpo": {"group_size": 2, "epochs": 1},
    "trpo": {"cg_iterations": 2, "line_search_steps": 2, "value_epochs": 1},
    "ppo": {"epochs": 1, "minibatch_size": 4},
    "pets": {
        "ensemble_size": 2,
        "horizon": 2,
        "cem_samples": 4,
        "cem_elites": 2,
        "cem_iterations": 1,
        "model_warmup_steps": 0,
        "model_train_interval": 3,
        "model_epochs": 1,
    },
    "alphazero": {
        "mcts_simulations": 3,
        "mcts_depth": 2,
        "max_children": 4,
        "model_warmup_steps": 0,
        "train_epochs": 1,
        "model_train_epochs": 1,
    },
}
NAMES = sorted(AGENTS)


def make_env(name: str) -> ChopstickEnv:
    config = load_config(CONFIG_DIR / f"{name}.yaml")
    bridge = MockUnityBridge(seed=0, max_steps=6)
    return ChopstickEnv(config=config, use_unity=False, bridge=bridge)


def make_agent(name: str, seed: int = 0) -> BaseAgent:
    set_seed(seed)
    settings = {**SMALL[name], "hidden_sizes": (16, 16), "max_steps": 6}
    return AGENTS[name](36, settings)


@pytest.fixture(params=NAMES)
def trained(request: pytest.FixtureRequest):
    """One agent after a short training episode, with its environment."""
    name = request.param
    env = make_env(name)
    agent = make_agent(name)
    stats = agent.run_episode(env, seed=0)
    yield agent, env, stats
    env.close()


def check_action(action: Any, env: ChopstickEnv, kind: str) -> None:
    """Fail unless the action fits the declared action space."""
    if kind == "discrete":
        assert isinstance(action, (int, np.integer))
        assert 0 <= action < env.action_space.n
        return
    assert isinstance(action, np.ndarray)
    assert action.shape == env.action_space.shape
    assert action.dtype == env.action_space.dtype
    assert np.isfinite(action).all()
    assert (action >= env.action_space.low).all()
    assert (action <= env.action_space.high).all()


def snapshot(state: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten a state dict, copying tensors. Step counters are not weights."""
    if isinstance(state, torch.Tensor):
        return {prefix: state.detach().clone()}
    if isinstance(state, dict):
        items = state.items()
    elif isinstance(state, (list, tuple)):
        items = enumerate(state)
    else:
        return {prefix: state}
    found: dict[str, Any] = {}
    for key, value in items:
        if key not in ("model_steps", "search_steps"):
            found.update(snapshot(value, f"{prefix}.{key}"))
    return found


def optimizer_state(agent: BaseAgent) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for name, value in vars(agent).items():
        for index, item in enumerate(value if isinstance(value, list) else [value]):
            if isinstance(item, torch.optim.Optimizer):
                found.update(snapshot(item.state_dict(), f"{name}.{index}"))
    return found


def assert_identical(before: dict, after: dict) -> None:
    assert before.keys() == after.keys()
    for key, value in before.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, after[key]), key
        else:
            assert value == after[key], key


def check_evaluation_is_read_only(agent: BaseAgent, env: ChopstickEnv) -> None:
    networks = snapshot(agent.networks_state())
    optimizers = optimizer_state(agent)
    with pytest.MonkeyPatch.context() as patch:

        def forbidden(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("evaluate() must not train")

        patch.setattr(agent, "run_episode", forbidden)
        patch.setattr(torch.optim.Adam, "step", forbidden)
        agent.evaluate(env, episodes=1, seed=1, max_steps=4)
    assert_identical(networks, snapshot(agent.networks_state()))
    assert_identical(optimizers, optimizer_state(agent))


@pytest.mark.parametrize("deterministic", [True, False])
def test_actions_fit_the_action_space(trained, deterministic: bool) -> None:
    agent, env, _ = trained
    observation, _ = env.reset(seed=1)
    for _ in range(3):
        action = agent.act(observation, deterministic=deterministic)
        check_action(action, env, agent.action_space_type)


def test_deterministic_actions_repeat(trained) -> None:
    agent, env, _ = trained
    observation, _ = env.reset(seed=1)
    first = agent.act(observation, deterministic=True)
    assert np.array_equal(first, agent.act(observation, deterministic=True))


def test_statistics_are_finite(trained) -> None:
    agent, _, stats = trained
    assert stats["steps"] > 0
    assert all(np.isfinite(value) for value in stats.values())
    assert np.isfinite(agent.last_loss)


def test_evaluation_is_read_only(trained) -> None:
    agent, env, _ = trained
    check_evaluation_is_read_only(agent, env)


def test_checkpoint_roundtrip(trained, tmp_path: Path) -> None:
    agent, env, _ = trained
    path = tmp_path / "agent.pt"
    agent.save(path)
    restored = make_agent(agent.name, seed=1)
    restored.load(path)
    assert_identical(snapshot(agent.networks_state()), snapshot(restored.networks_state()))
    assert restored.total_steps == agent.total_steps
    assert restored.episodes == agent.episodes
    observation, _ = env.reset(seed=1)
    assert np.array_equal(
        agent.act(observation, deterministic=True),
        restored.act(observation, deterministic=True),
    )


@pytest.mark.parametrize("name", NAMES)
def test_rejects_another_agents_checkpoint(name: str, tmp_path: Path) -> None:
    other = NAMES[(NAMES.index(name) + 1) % len(NAMES)]
    path = tmp_path / "other.pt"
    make_agent(other).save(path)
    with pytest.raises(ValueError, match="checkpoint is for"):
        make_agent(name).load(path)


@pytest.mark.parametrize("name", NAMES)
def test_environment_control_mode(name: str) -> None:
    agent = make_agent(name)
    env = make_env(name)
    validate_agent_environment(name, agent, env)
    env.control_mode = (
        "continuous" if agent.action_space_type == "discrete" else "discrete"
    )
    with pytest.raises(ValueError, match="control_mode"):
        validate_agent_environment(name, agent, env)
    env.close()


def test_out_of_bounds_action_is_caught() -> None:
    env = make_env("ppo")
    with pytest.raises(AssertionError):
        check_action(env.action_space.high + 1.0, env, "continuous")
    env.close()


def test_weight_update_during_evaluation_is_caught() -> None:
    env = make_env("ppo")
    agent = make_agent("ppo")
    original = agent.act

    def leaky_act(observation: np.ndarray, deterministic: bool = False) -> Any:
        with torch.no_grad():
            agent.policy.log_std.add_(0.1)
        return original(observation, deterministic=deterministic)

    agent.act = leaky_act
    with pytest.raises(AssertionError):
        check_evaluation_is_read_only(agent, env)
    env.close()