"""
STRATOS — Phase 4.2: Baseline Policies
stratos/policies/baselines.py

Three reference policies for evaluating and comparing agent performance.
All policies follow the same callable interface:

    policy(obs: np.ndarray) -> int   # returns ActionType int (0–3)

They are stateless and can be passed directly to DatasetBuilder.collect()
or StratosEnv.run().

Action index mapping:
    0 — DO_NOTHING
    1 — REDUCE_LOAD
    2 — RESET_CPU
    3 — COOLING_MODE

Observation vector layout (index):
    0 — battery_level
    1 — temperature
    2 — cpu_health
    3 — communication_health
    4 — radiation_intensity
"""

from __future__ import annotations

import numpy as np
from stratos.environment.actions import ActionType


# ---------------------------------------------------------------------------
# Baseline 1: No-action (pure survival baseline)
# ---------------------------------------------------------------------------

def no_action_policy(obs: np.ndarray) -> int:
    """
    Always returns DO_NOTHING.
    Establishes the lower-bound performance baseline.
    """
    return int(ActionType.DO_NOTHING)


# ---------------------------------------------------------------------------
# Baseline 2: Random policy
# ---------------------------------------------------------------------------

def random_policy(obs: np.ndarray, rng: np.random.Generator | None = None) -> int:
    """
    Samples a uniformly random action each step.

    Parameters
    ----------
    obs : np.ndarray
        Current observation (unused — random policy is obs-agnostic).
    rng : np.random.Generator | None
        Optional seeded generator for reproducible random play.
        Defaults to numpy's global RNG if None.
    """
    n_actions = len(ActionType)
    if rng is not None:
        return int(rng.integers(0, n_actions))
    return int(np.random.randint(0, n_actions))


def make_random_policy(seed: int | None = None):
    """
    Factory that returns a seeded random policy callable.

    Example
    -------
    policy = make_random_policy(seed=42)
    df = builder.collect(n_episodes=50, policy=policy)
    """
    rng = np.random.default_rng(seed)
    def _policy(obs: np.ndarray) -> int:
        return random_policy(obs, rng=rng)
    _policy.__name__ = "random_policy"
    return _policy


# ---------------------------------------------------------------------------
# Baseline 3: Heuristic policy (temperature + CPU reactive)
# ---------------------------------------------------------------------------

def heuristic_policy(obs: np.ndarray) -> int:
    """
    Simple threshold-based reactive policy.

    Rules (evaluated in priority order):
        1. temperature > 0.70  → COOLING_MODE   (prevent thermal failure)
        2. cpu_health   < 0.40  → RESET_CPU      (recover critical compute)
        3. temperature > 0.55  → REDUCE_LOAD    (mild thermal management)
        4. otherwise           → DO_NOTHING

    This policy is not optimal but outperforms random and no-action baselines
    under medium and high radiation because it reacts to the most dangerous
    degradation axes first.

    Observation layout:
        obs[0] battery_level
        obs[1] temperature
        obs[2] cpu_health
        obs[3] communication_health
        obs[4] radiation_intensity
    """
    temperature = float(obs[1])
    cpu_health  = float(obs[2])

    if temperature > 0.70:
        return int(ActionType.COOLING_MODE)
    if cpu_health < 0.40:
        return int(ActionType.RESET_CPU)
    if temperature > 0.55:
        return int(ActionType.REDUCE_LOAD)
    return int(ActionType.DO_NOTHING)


# ---------------------------------------------------------------------------
# Registry — maps name → callable (for ExperimentRunner convenience)
# ---------------------------------------------------------------------------

BASELINE_POLICIES = {
    "no_action":  no_action_policy,
    "random":     make_random_policy(),   # default un-seeded random
    "heuristic":  heuristic_policy,
}
