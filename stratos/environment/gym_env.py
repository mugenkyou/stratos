"""
Gymnasium interface to the STRATOS environment.

Observation tracks (see stratos.contracts):
  telemetry   obs_v1, 11 noisy fields. The default, and the only track that
              may be compared with other telemetry-only controllers.
  privileged  privileged_v1, 13 noiseless fields including the true fault
              flags. For reference controllers and causal data collection.

Actions: Discrete(8), action_v1.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .. import rewards
from ..contracts import ACTION_CONTRACT, ACTION_NAMES, PRIVILEGED_V1, get_contract
from .actions import ACTION_COSTS  # noqa: F401  re-exported for existing imports
from .diagnosis import DEFAULT_DIAGNOSIS_NOISE
from .fault_injection import SENSOR_STREAM, FaultInjector
from .observation import TelemetryObserver
from .state_model import PhysicsConfig, StateBounds, SubsystemState
from .stratos_env import StratosEnv

# Keys of the core info that a telemetry controller may see. Everything else
# (fault events, true extremes) is available through env.core for logging.
_PUBLIC_INFO = ("step", "done", "failure_reason", "action", "diagnosis")


class StratosGymEnv(gym.Env):
    """
    Parameters
    ----------
    fault_injector : FaultInjector | None
        None gives a fault-free episode.
    initial_state, bounds, max_steps
        Passed to the core environment. Reaching max_steps truncates.
    seed : int | None
        Seed of the first episode. reset(seed=...) overrides it.
    reward_version : "v1" | "v2" | "v3"
    track : "telemetry" | "privileged"
    physics : preset name or PhysicsConfig
    diagnosis_noise : float
        Corruption probability per diagnosis field.
    training_mode : bool | None
        True suppresses the injector's held-out faults, False enables them,
        None leaves the injector as it was configured.
    on_reset : callable | None
        ``on_reset(core, seed) -> raw observation``, run after every core reset
        to set up a scenario (used by the missions).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        fault_injector:  Optional[FaultInjector]  = None,
        initial_state:   Optional[SubsystemState] = None,
        bounds:          Optional[StateBounds]    = None,
        max_steps:       int                      = 1000,
        seed:            Optional[int]            = None,
        reward_version:  str                      = "v2",
        training_mode:   Optional[bool]           = None,
        track:           str                      = "telemetry",
        physics:         "str | PhysicsConfig | None" = None,
        diagnosis_noise: float                    = DEFAULT_DIAGNOSIS_NOISE,
        on_reset:        Optional[Callable[[StratosEnv, Optional[int]], Dict]] = None,
    ) -> None:
        super().__init__()
        self._on_reset = on_reset
        self.contract = get_contract(track)
        self._reward_version = rewards.resolve_version(reward_version)
        self._injector = fault_injector
        if fault_injector is not None and training_mode is not None:
            fault_injector.training_mode = training_mode
        self._core = StratosEnv(
            initial_state=initial_state,
            bounds=bounds,
            max_steps=max_steps,
            fault_injector=fault_injector,
            seed=seed,
            physics=physics,
            diagnosis_noise=diagnosis_noise,
        )
        self._max_steps = max_steps
        self._radiation_intensity = self._compute_radiation_intensity()
        self._observer = TelemetryObserver(max_steps, self._radiation_intensity)

        self._initial_seed = seed
        self._seeded = False
        self.observation_space = spaces.Box(
            low=self.contract.low, high=self.contract.high, dtype=np.float32
        )
        self.action_space = spaces.Discrete(len(ACTION_NAMES))

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Start an episode. A seed fixes physics, faults, sensor noise and
        diagnosis noise. Later resets without a seed give new episodes that
        are still determined by that first seed.
        """
        if seed is None and not self._seeded:
            seed = self._initial_seed
        super().reset(seed=seed)
        if seed is not None:
            self._seeded = True
        elif self._seeded:
            seed = int(self.np_random.integers(2**31 - 1))

        raw = self._core.reset(seed=seed)
        if self._on_reset is not None:
            raw = self._on_reset(self._core, seed)
        self._raw = raw
        self.episode_seed = seed
        self._observer.reset(None if seed is None else np.random.default_rng([seed, SENSOR_STREAM]))
        return self._observe(raw, 0), {"step": 0, **self.describe()}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Apply an action ID. An invalid ID raises and leaves the episode unchanged."""
        raw, _, core_info = self._core.step(action)
        self._raw = raw
        terminated, truncated = core_info["terminated"], core_info["truncated"]
        reward, components = rewards.compute(self._reward_version, raw, int(action), terminated)

        if self.contract.track == "privileged":
            info = dict(core_info)
        else:
            info = {k: core_info[k] for k in _PUBLIC_INFO}
        info.update(
            terminated=terminated,
            truncated=truncated,
            reward=reward,
            reward_version=self._reward_version,
            **components,
        )
        return self._observe(raw, core_info["step"]), reward, terminated, truncated, info

    def close(self) -> None:
        pass

    def describe(self) -> Dict[str, str]:
        """The versions that define this environment, for run metadata."""
        return {
            "obs_contract": self.contract.name,
            "track": self.contract.track,
            "action_contract": ACTION_CONTRACT,
            "reward_version": self._reward_version,
            "physics_preset": self._core.physics.name,
        }

    def privileged_observation(self) -> np.ndarray:
        """The current step as privileged_v1, whatever track this environment serves."""
        return np.array([self._raw[k] for k in PRIVILEGED_V1.names], dtype=np.float32)

    def set_profile(self, profile) -> None:
        """Change the radiation in the middle of an episode. For interactive use."""
        if self._injector is None:
            raise RuntimeError("this environment has no fault injector")
        self._injector.set_profile(profile)
        self._radiation_intensity = self._compute_radiation_intensity()
        self._observer.set_radiation(self._radiation_intensity)

    @property
    def core(self) -> StratosEnv:
        """The simulator itself: true state, history and fault log."""
        return self._core

    @property
    def max_steps(self) -> int:
        return self._max_steps

    @property
    def radiation_intensity(self) -> float:
        """Radiation severity in [0, 1]; also scales the sensor noise."""
        return self._radiation_intensity

    def _observe(self, raw: Dict[str, float], step: int) -> np.ndarray:
        if self.contract.track == "telemetry":
            return self._observer.observe(raw, step)
        return self.privileged_observation()

    def _compute_radiation_intensity(self) -> float:
        """Mean of the profile's static fault probabilities, capped at 1."""
        if self._injector is None:
            return 0.0
        p = self._injector.profile
        return float(min((p.p_seu + p.p_latchup + p.p_telemetry) / 3.0, 1.0))
