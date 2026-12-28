"""Sample accounting for all seven agents.

``steps`` counts env.step() calls, ``model_steps`` counts transitions predicted
by a learned model, and ``search_steps`` counts MCTS simulations.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from chopstick_rl.environment.chopstick_env import ChopstickEnv
from chopstick_rl.environment.mock_unity import MockUnityBridge
from chopstick_rl.training.config import CONFIG_DIR, load_config
from chopstick_rl.training.train import AGENTS, summarize_rows

MAX_STEPS = 6

SHORT: dict[str, dict[str, Any]] = {
    "dqn": {"batch_size": 4},
    "reinforce": {},
    "grpo": {"group_size": 3, "epochs": 1},
    "trpo": {"cg_iterations": 2, "line_search_steps": 2, "value_epochs": 1},
    "ppo": {"epochs": 1, "minibatch_size": 4},
    "pets": {
        "ensemble_size": 2,
        "horizon": 2,
        "cem_samples": 4,
        "cem_elites": 2,
        "cem_iterations": 2,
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


def run_one(name: str) -> tuple[Any, dict[str, Any], int]:
    """Train one short episode and count the real env.step() calls."""
    config = load_config(CONFIG_DIR / f"{name}.yaml")
    env = ChopstickEnv(
        config=config,
        use_unity=False,
        bridge=MockUnityBridge(seed=0, max_steps=MAX_STEPS),
    )
    agent = AGENTS[name](36, {**SHORT[name], "max_steps": MAX_STEPS})
    calls = 0
    original = env.step

    def counted_step(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    env.step = counted_step
    try:
        stats = agent.run_episode(env, seed=0)
    finally:
        env.close()
    return agent, stats, calls


def test_every_agent_is_covered() -> None:
    assert set(SHORT) == set(AGENTS)


@pytest.mark.parametrize("name", sorted(SHORT))
def test_real_steps_match_env_calls(name: str) -> None:
    agent, stats, calls = run_one(name)
    assert stats["steps"] == agent.total_steps == calls
    assert stats["model_steps"] == agent.model_steps
    assert stats["search_steps"] == agent.search_steps


@pytest.mark.parametrize("name", ["dqn", "reinforce", "grpo", "trpo", "ppo"])
def test_model_free_agents_simulate_nothing(name: str) -> None:
    agent, _, _ = run_one(name)
    assert agent.model_steps == 0
    assert agent.search_steps == 0


def test_grpo_group_rollouts_are_real_steps() -> None:
    _, stats, calls = run_one("grpo")
    assert stats["steps"] == calls == SHORT["grpo"]["group_size"] * MAX_STEPS


def test_pets_counts_imagined_transitions() -> None:
    _, stats, calls = run_one("pets")
    settings = SHORT["pets"]
    per_action = (
        settings["cem_iterations"] * settings["cem_samples"] * settings["horizon"]
    )
    assert stats["model_steps"] == calls * per_action
    assert stats["search_steps"] == 0


def test_alphazero_counts_simulations() -> None:
    _, stats, calls = run_one("alphazero")
    simulations = calls * SHORT["alphazero"]["mcts_simulations"]
    assert stats["search_steps"] == simulations
    # The agent also counts each learned-model transition inside the tree.
    assert 0 < stats["model_steps"] <= simulations * SHORT["alphazero"]["mcts_depth"]


def test_summary_keeps_the_three_counts_apart() -> None:
    data = pd.DataFrame([{"steps": 5, "model_steps": 7, "search_steps": 11}] * 2)
    summary = summarize_rows(data, "alphazero", "train", 0, 2)
    assert summary["real_env_steps"] == 10
    assert summary["model_sim_steps"] == 14
    assert summary["search_sim_steps"] == 22