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


@register_controller("diagnose_first")
class DiagnoseFirst(Controller):
    """
    Asks for a diagnosis when a sensor moves, then runs the matching repair.
    The only baseline that depends on the quality of the diagnosis report.
    """

    # An SEU damages the computer and the memory, so it needs a reset and then a
    # scrub. No action repairs a power fault faster than waiting does.
    REPAIR = {"memory": (2,), "seu": (1, 2), "latchup": (3,), "thermal": (5,)}
    RESETS = 5    # per episode: each costs 0.1 of link quality, and losing the link ends the mission
    PAUSE = 5     # steps for a repair to show in the telemetry

    def reset(self, seed=None):
        self._previous, self._wait, self._resets, self._queue = None, 0, 0, []

    def act(self, obs, info):
        now, before = self.read(obs), self._previous
        self._previous = now
        if info["diagnosis"]:
            self._wait = self.PAUSE
            self._queue = list(self.REPAIR.get(info["diagnosis"]["top_fault"], ()))
        if self._queue:
            action = self._queue.pop(0)
            if action != 1:
                return action
            self._resets += 1
            if self._resets <= self.RESETS:
                return action
            return self._queue.pop(0) if self._queue else 0
        self._wait = max(0, self._wait - 1)
        if before is None or self._wait:
            return 0
        moved = (before["memory_integrity"] - now["memory_integrity"] > 0.01
                 or abs(now["voltage"] - before["voltage"]) > 0.03
                 or before["battery_soc"] - now["battery_soc"] > 0.02
                 or now["current_draw"] - before["current_draw"] > 0.05
                 or now["cpu_temperature"] > 0.70)
        return 7 if moved else 0
