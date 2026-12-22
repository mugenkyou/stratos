"""
Causal controllers.

causal         the original STRATOS policy. It reads true fault flags and
               hidden state, so it is a privileged reference.
causal_sensor  the same graph, equations and intervention ranking, but every
               fault flag is estimated from public telemetry.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional

import numpy as np

from stratos.causal.scm import PureCausalPolicy
from stratos.contracts import OBS_V1, ContractError
from stratos.controllers.base import Controller, register_controller


@register_controller("causal", track="privileged")
class CausalPrivileged(Controller):
    def __init__(self, path: str) -> None:
        self.policy = PureCausalPolicy.load(path)
        if self.policy.track != "privileged":
            raise ContractError(f"{path} was fitted on the {self.policy.track} track; use causal_sensor")
        self._source = str(path)
        self.last: Dict[str, Any] = {}

    def reset(self, seed=None):
        self.policy.reset(seed)

    def act(self, obs, info):
        action, self.last = self.policy.select_action(obs, core_state=info["state"])
        return action

    def describe(self) -> Dict[str, Any]:
        return {**super().describe(), "checkpoint": self._source,
                "graph_origin": self.policy.scm.graph_origin}

    @property
    def decision(self):
        return {"reason": self.last.get("reason")}


class FaultEstimator:
    """
    Estimates the privileged_v1 vector from obs_v1.

    A flag is raised when a sensor moves in one step by more than it does in
    99.9% of fault-free steps, or crosses the simulator's published limit. The
    step limits come from calibrate(), which only sees telemetry.
    """

    # sensor, sign of the change a fault causes (0 = either), hard limit
    _RULES = {
        "latchup": ("current_draw", 1, None),
        "thermal": ("cpu_temperature", 1, 0.90),
        "memory": ("memory_integrity", -1, 0.15),
        "power": ("voltage", 0, None),
    }

    def __init__(self, limits: Dict[str, float]) -> None:
        self.limits = dict(limits)
        self.reset()

    def reset(self) -> None:
        self._previous: Optional[np.ndarray] = None
        self._recent: deque = deque(maxlen=10)

    @classmethod
    def calibrate(cls, observations: np.ndarray, quantile: float = 0.999) -> "FaultEstimator":
        """observations: consecutive obs_v1 rows of one or more fault-free episodes."""
        steps = np.diff(observations, axis=0)
        steps = steps[observations[1:, OBS_V1.index("episode_progress")] > 0]
        limits = {}
        for fault, (sensor, sign, _) in cls._RULES.items():
            change = steps[:, OBS_V1.index(sensor)]
            limits[fault] = float(np.quantile(np.abs(change) if sign == 0 else sign * change, quantile))
        return cls(limits)

    def update(self, obs: np.ndarray) -> np.ndarray:
        flags = {}
        for fault, (sensor, sign, hard) in self._RULES.items():
            i = OBS_V1.index(sensor)
            change = 0.0 if self._previous is None else float(obs[i] - self._previous[i])
            moved = abs(change) if sign == 0 else sign * change
            crossed = hard is not None and (obs[i] - hard) * sign > 0
            flags[fault] = float(moved > self.limits[fault] or crossed)
        self._previous = np.asarray(obs)
        self._recent.append(any(flags.values()))
        # An upset changes cpu_health, which no sensor reports: it stays 0 here.
        return np.array([*obs[:7], 0.0, flags["latchup"], flags["thermal"], flags["memory"],
                         flags["power"], sum(self._recent) / 10.0], dtype=np.float32)


@register_controller("causal_sensor")
class CausalSensor(Controller):
    def __init__(self, path: str) -> None:
        self.policy = PureCausalPolicy.load(path)
        if self.policy.track != "telemetry":
            raise ContractError(f"{path} was fitted on privileged data; train with --track telemetry")
        self.estimator = FaultEstimator(self.policy.estimator_limits)
        self._source = str(path)
        self.last: Dict[str, Any] = {}

    def reset(self, seed=None):
        self.policy.reset(seed)
        self.estimator.reset()

    def act(self, obs, info):
        estimate = self.estimator.update(obs)
        action, details = self.policy.select_action(estimate, core_state=None)
        self.last = {**details, "estimated_flags": estimate[7:12].tolist()}
        return action

    def describe(self) -> Dict[str, Any]:
        return {**super().describe(), "checkpoint": self._source,
                "graph_origin": self.policy.scm.graph_origin}

    @property
    def decision(self):
        return {k: self.last.get(k) for k in ("reason", "estimated_flags")}
