"""Builds the obs_v1 telemetry vector. Shared by Gymnasium and OpenEnv."""

from __future__ import annotations

from collections import deque
from typing import Mapping, Optional

import numpy as np

from ..contracts import OBS_V1

_SENSOR_NAMES = OBS_V1.names[:7]
_PROGRESS = OBS_V1.index("episode_progress")


class TelemetryObserver:
    """
    Turns the core observation into obs_v1.

    Gaussian sensor noise, with standard deviation 0.01 + 0.03 * radiation,
    is added to every field except episode_progress, which comes from the
    onboard clock. Results are clipped to each field's declared range, so the
    signed fields keep their sign.
    """

    def __init__(self, max_steps: int, radiation: float = 0.0) -> None:
        self._max_steps = max(int(max_steps), 1)
        self.set_radiation(radiation)
        self.reset(None)

    def set_radiation(self, radiation: float) -> None:
        self._sigma = 0.01 + 0.03 * float(radiation)

    def reset(self, rng: Optional[np.random.Generator]) -> None:
        self._rng = rng if rng is not None else np.random.default_rng()
        self._previous_soc: Optional[float] = None
        self._memory: deque = deque(maxlen=5)

    def observe(self, raw: Mapping[str, float], step: int) -> np.ndarray:
        sensors = [float(raw[name]) for name in _SENSOR_NAMES]
        soc, memory = float(raw["battery_soc"]), float(raw["memory_integrity"])
        self._memory.append(memory)
        delta = 0.0 if self._previous_soc is None else soc - self._previous_soc
        self._previous_soc = soc
        values = np.array(sensors + [
            delta,
            float(raw["cpu_temperature"]) - float(raw["power_temperature"]),
            float(np.std(self._memory)),
            step / self._max_steps,
        ])
        noise = self._rng.normal(0.0, self._sigma, values.shape)
        noise[_PROGRESS] = 0.0
        return np.clip(values + noise, OBS_V1.low, OBS_V1.high).astype(np.float32)
