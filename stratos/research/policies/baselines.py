"""
Baseline policies.

Reference policies for evaluating and comparing agent performance.
All policies follow the same callable interface:

    policy(obs: np.ndarray) -> int   # an action_v1 ID (0-7)

They are stateless and can be passed directly to DatasetBuilder.collect()
or StratosEnv.run().

Phase 5 Observation vector layout (13D — index -> channel):
    0  — voltage
    1  — current_draw
    2  — battery_soc
    3  — cpu_temperature
    4  — power_temperature
    5  — memory_integrity
    6  — cpu_load
    7  — seu_flag
    8  — latchup_flag
    9  — thermal_fault_flag
    10 — memory_fault_flag
    11 — power_fault_flag
    12 — recent_fault_count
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

def random_policy(obs: np.ndarray, rng: "np.random.Generator | None" = None) -> int:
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


def make_random_policy(seed: "int | None" = None):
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
        1. cpu_temperature > 0.70  -> COOLING_MODE   (prevent thermal failure)
        2. cpu_load        < 0.40  -> RESET_CPU      (recover critical compute)
        3. cpu_temperature > 0.55  -> REDUCE_LOAD    (mild thermal management)
        4. otherwise               -> DO_NOTHING

    This policy is not optimal but outperforms random and no-action baselines
    under medium and high radiation because it reacts to the most dangerous
    degradation axes first.

    Phase 5 obs layout:
        obs[3]  cpu_temperature   <- thermal checks (formerly obs[1] temperature)
        obs[6]  cpu_load          <- CPU health proxy (formerly obs[2] cpu_health)
    """
    temperature = float(obs[3])   # cpu_temperature
    cpu_health  = float(obs[6])   # cpu_load as CPU health proxy

    if temperature > 0.70:
        return int(ActionType.COOLING_MODE)
    if cpu_health < 0.20:
        return int(ActionType.RESET_CPU)
    if temperature > 0.55:
        return int(ActionType.REDUCE_LOAD)
    return int(ActionType.DO_NOTHING)


def telemetry_heuristic_policy(obs: np.ndarray) -> int:
    """
    Threshold policy for the default benchmark heuristic. Uses the first seven
    fields, which obs_v1 and privileged_v1 share.

    heuristic_policy() reads low CPU load as poor CPU health and resets the
    computer. Load is not health, and each reset costs link quality, so under
    normal load noise it can end a healthy mission. This policy only acts on a
    reading that is out of range, and uses the cheapest action for it.
    """
    voltage, current, _, cpu_temperature, _, memory, _ = (float(v) for v in obs[:7])
    if cpu_temperature > 0.80:
        return int(ActionType.THERMAL_THROTTLING)
    if memory < 0.80:
        return int(ActionType.MEMORY_SCRUB)
    if voltage < 0.50:
        return int(ActionType.POWER_CYCLE)
    if cpu_temperature > 0.70 or current > 0.70:
        return int(ActionType.LOAD_SHEDDING)
    return int(ActionType.NO_ACTION)


# ---------------------------------------------------------------------------
# Registry — maps name -> callable (for ExperimentRunner convenience)
# ---------------------------------------------------------------------------

BASELINE_POLICIES = {
    "no_action":  no_action_policy,
    "random":     make_random_policy(),   # default un-seeded random
    "heuristic":  heuristic_policy,
    "telemetry_heuristic": telemetry_heuristic_policy,
}
