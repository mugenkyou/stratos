"""Reference controllers with no learned parameters."""

from __future__ import annotations

import numpy as np

from stratos.contracts import ACTION_NAMES, PRIVILEGED_V1
from stratos.controllers.base import Controller, register_controller
from stratos.research.policies.baselines import heuristic_policy, telemetry_heuristic_policy

_FLAGS = slice(PRIVILEGED_V1.index("seu_flag"), PRIVILEGED_V1.index("power_fault_flag") + 1)


@register_controller("no_action")
class NoAction(Controller):
    """Never intervenes: measures natural recovery."""

    def act(self, obs, info):
        return 0


@register_controller("random")
class Random(Controller):
    """Uniform over all eight actions."""

    def reset(self, seed=None):
        self._rng = np.random.default_rng(seed)

    def act(self, obs, info):
        return int(self._rng.integers(len(ACTION_NAMES)))


@register_controller("heuristic")
class Heuristic(Controller):
    """Acts on out-of-range telemetry with the cheapest matching action."""

    def act(self, obs, info):
        return telemetry_heuristic_policy(obs)


@register_controller("heuristic_v1")
class HeuristicV1(Controller):
    """The original STRATOS thresholds, kept for comparison with old results."""

    def act(self, obs, info):
        return heuristic_policy(obs)


@register_controller("rule_privileged", track="privileged")
class RulePrivileged(Controller):
    """Maps true fault flags to an action. Collects the causal training data."""

    def act(self, obs, info):
        return rule_policy(obs)


def rule_policy(obs: np.ndarray) -> int:
    """Rule policy on a privileged_v1 vector (true or estimated flags)."""
    seu, latchup, thermal, memory, power = obs[_FLAGS] > 0.5
    temperature, current, integrity = obs[3], obs[1], obs[5]
    if seu + latchup + thermal + memory + power >= 2:
        return 6
    if thermal or temperature > 0.70:
        return 5
    if latchup or current > 0.75:
        return 4
    if memory or integrity < 0.50:
        return 2
    if seu:
        return 1
    if power:
        return 4
    return 3 if temperature > 0.55 else 0
