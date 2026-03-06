"""
STRATOS — Phase 4 + 5: RL Interface
gym_env.py

Wraps StratosEnv as a Gymnasium-compatible environment for use with SB3 and
other RL frameworks. No physics, fault logic, or action definitions are changed.

Observation space (Box, float32, shape=(13,)) — in order:
  [0]  voltage              — regulated bus voltage
  [1]  current_draw         — load current draw
  [2]  battery_soc          — battery state-of-charge
  [3]  cpu_temperature      — CPU die temperature
  [4]  power_temperature    — power regulator temperature
  [5]  memory_integrity     — SRAM/flash integrity
  [6]  cpu_load             — processor utilisation
  [7]  seu_flag             — 1 if SEU fired this step
  [8]  latchup_flag         — 1 if LATCH_UP fired this step
  [9]  thermal_fault_flag   — 1 if temperature > thermal limit
  [10] memory_fault_flag    — 1 if memory_integrity below threshold
  [11] power_fault_flag     — 1 if battery below critical
  [12] recent_fault_count   — faults in last 10 steps / 10

Action space: Discrete(7) → ActionType.{NO_ACTION, SUBSYSTEM_RESET, MEMORY_SCRUB,
                                           LOAD_SHEDDING, POWER_CYCLE,
                                           THERMAL_THROTTLING, ISOLATE_SUBSYSTEM}

Reward:
  +SURVIVAL_BONUS per step alive
  - ACTION_COST[action]
  - FAILURE_PENALTY on terminal step (failure only, not timeout)
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .stratos_env import StratosEnv, OBS_KEYS, OBS_DIM
from .state_model import SubsystemState, StateBounds
from .fault_injection import FaultInjector, RadiationProfile
from .actions import ActionType


# ---------------------------------------------------------------------------
# Reward constants
# ---------------------------------------------------------------------------

SURVIVAL_BONUS: float = 1.0
FAILURE_PENALTY: float = -50.0

ACTION_COSTS: Dict[int, float] = {
    ActionType.NO_ACTION:          0.0,
    ActionType.SUBSYSTEM_RESET:    1.5,
    ActionType.MEMORY_SCRUB:       0.8,
    ActionType.LOAD_SHEDDING:      0.5,
    ActionType.POWER_CYCLE:        2.0,
    ActionType.THERMAL_THROTTLING: 1.0,
    ActionType.ISOLATE_SUBSYSTEM:  1.2,
}


# ---------------------------------------------------------------------------
# Gymnasium environment
# ---------------------------------------------------------------------------

class StratosGymEnv(gym.Env):
    """
    Gymnasium wrapper around StratosEnv for RL training and evaluation.

    Compatible with Stable-Baselines3 and any Gymnasium-compliant framework.

    Parameters
    ----------
    fault_injector : FaultInjector | None
        Radiation fault engine. None → deterministic Phase 1 behaviour.
    initial_state : SubsystemState | None
    bounds : StateBounds | None
    max_steps : int
        Episode truncation limit (default 1000).
    seed : int | None
        Physics noise RNG seed for reproducibility.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        fault_injector: Optional[FaultInjector] = None,
        initial_state: Optional[SubsystemState] = None,
        bounds: Optional[StateBounds] = None,
        max_steps: int = 1000,
        seed: Optional[int] = None,
    ) -> None:

        super().__init__()

        self._core = StratosEnv(
            initial_state=initial_state,
            bounds=bounds,
            max_steps=max_steps,
            fault_injector=fault_injector,
            seed=seed,
        )
        self._injector = fault_injector
        self._radiation_intensity: float = self._compute_radiation_intensity()

        # --- Spaces ---
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(7)   # NO_ACTION … ISOLATE_SUBSYSTEM


        # Track last obs for trajectory logger support
        self._last_obs: np.ndarray = np.zeros(OBS_DIM, dtype=np.float32)

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Reset the environment to initial conditions.

        Parameters
        ----------
        seed : int | None
            Seeds numpy's global RNG for SB3 compatibility.
        options : dict | None
            Ignored. Present for API compliance.

        Returns
        -------
        obs : np.ndarray, shape (13,)
        info : dict
        """
        super().reset(seed=seed)

        obs_dict = self._core.reset()
        obs = self._obs_to_array(obs_dict)
        self._last_obs = obs

        info = {"step": 0}
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Apply action and advance one timestep.

        Parameters
        ----------
        action : int
            Index into ActionType (0-3).

        Returns
        -------
        obs         : np.ndarray, shape (13,)
        reward      : float
        terminated  : bool — True on subsystem failure
        truncated   : bool — True on max_steps timeout
        info        : dict
        """
        obs_dict, done, core_info = self._core.step(action)
        obs = self._obs_to_array(obs_dict)
        self._last_obs = obs

        # Determine termination type
        reason = core_info.get("failure_reason", "")
        terminated = done and not reason.startswith("MAX_STEPS")
        truncated  = done and reason.startswith("MAX_STEPS")

        # Compute reward
        reward = self._compute_reward(action, terminated)

        info = {
            **core_info,
            "terminated": terminated,
            "truncated":  truncated,
            "reward":     reward,
        }

        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        """No-op. Present for API compliance."""
        pass

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def core(self) -> StratosEnv:
        """Access the underlying StratosEnv (true state, history, fault log)."""
        return self._core

    @property
    def radiation_intensity(self) -> float:
        """Normalised radiation severity [0, 1] for the current episode."""
        return self._radiation_intensity

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _obs_to_array(self, obs_dict: Dict[str, float]) -> np.ndarray:
        """Convert 13-key telemetry dict to float32 array in OBS_KEYS order."""
        return np.array(
            [obs_dict[k] for k in OBS_KEYS],
            dtype=np.float32,
        )

    def _compute_reward(self, action: int, terminated: bool) -> float:
        """
        Reward = survival bonus - action cost - failure penalty.

        Costly actions (RESET_CPU: -1.5/step, COOLING_MODE: -1.0/step)
        must extend the episode by more steps than they cost to be worth using.
        """
        cost = ACTION_COSTS.get(ActionType(action), 0.0)
        penalty = FAILURE_PENALTY if terminated else 0.0
        return float(SURVIVAL_BONUS - cost + penalty)

    def _compute_radiation_intensity(self) -> float:
        """
        Map the active FaultInjector profile to a normalised intensity scalar.

        Uses the mean of per-step fault probabilities as a proxy for severity.
        Range [0, 1]. 0.0 if no injector is attached.
        """
        if self._injector is None:
            return 0.0
        p = self._injector.profile
        raw = (p.p_seu + p.p_latchup + p.p_telemetry) / 3.0
        return float(min(raw, 1.0))
