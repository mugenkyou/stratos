"""
STRATOS — Phase 1: Core State Engine
stratos_env.py

Main simulation environment runner. Provides a Gym-compatible reset/step
interface without requiring gym as a dependency in Phase 1.

Future phases will:
  - Add noisy telemetry in _get_observation()
  - Wrap this class in gym.Env
  - Plug in fault injection before the transition step
  - Receive and apply recovery actions
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .state_model import (
    SubsystemState,
    StateBounds,
    StateTransition,
    check_failure,
)


class StratosEnv:
    """
    Discrete-time satellite subsystem simulation environment.

    Phase 1 capabilities
    --------------------
    - Deterministic state evolution via causal subsystem chain
    - Episode termination on failure conditions
    - Full history logging for dataset generation
    - Gym-compatible interface (reset / step)

    Phase 2 hooks (not active)
    --------------------------
    - _get_observation() is a placeholder for noisy telemetry
    - step() accepts an unused `action` parameter for future compatibility

    Parameters
    ----------
    initial_state : SubsystemState, optional
        Override default initial conditions.
    bounds : StateBounds, optional
        Override default failure thresholds.
    max_steps : int
        Hard upper limit on episode length (default 5000).
    """

    def __init__(
        self,
        initial_state: Optional[SubsystemState] = None,
        bounds: Optional[StateBounds] = None,
        max_steps: int = 5000,
    ) -> None:
        self._initial_state: SubsystemState = initial_state or SubsystemState()
        self._bounds: StateBounds = bounds or StateBounds()
        self._max_steps: int = max_steps

        # Runtime state (populated by reset)
        self._state: SubsystemState = SubsystemState()
        self._step_count: int = 0
        self._done: bool = False
        self._history: List[dict] = []

        # Initialise
        self.reset()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def reset(self) -> dict:
        """
        Reset the environment to initial conditions.

        Returns
        -------
        dict
            Initial observation (true state in Phase 1).
        """
        self._state = SubsystemState(
            battery_level=self._initial_state.battery_level,
            temperature=self._initial_state.temperature,
            cpu_health=self._initial_state.cpu_health,
            communication_health=self._initial_state.communication_health,
        )
        self._step_count = 0
        self._done = False
        self._history = []

        obs = self._get_observation(self._state)
        self._log_step(obs, done=False, failure_reason="")
        return obs

    def step(self, action=None) -> Tuple[dict, bool, dict]:
        """
        Advance the simulation by one discrete timestep.

        Parameters
        ----------
        action : any, optional
            Reserved for Phase 2 recovery actions. Ignored in Phase 1.

        Returns
        -------
        observation : dict
            Observed satellite telemetry (true state in Phase 1).
        done : bool
            True if a failure condition has been triggered or max_steps reached.
        info : dict
            Diagnostic metadata: step number, failure_reason.

        Raises
        ------
        RuntimeError
            If step() is called after the episode has ended without reset().
        """
        if self._done:
            raise RuntimeError(
                "Episode has ended. Call reset() before stepping again."
            )

        # --- Transition ---
        self._state = StateTransition.step(self._state)
        self._step_count += 1

        # --- Failure check ---
        failed, reason = check_failure(self._state, self._bounds)
        timeout = self._step_count >= self._max_steps
        done = failed or timeout

        if timeout and not failed:
            reason = f"MAX_STEPS reached ({self._max_steps})"

        self._done = done

        obs = self._get_observation(self._state)
        self._log_step(obs, done=done, failure_reason=reason)

        info = {
            "step": self._step_count,
            "failure_reason": reason,
            "done": done,
        }
        return obs, done, info

    def run(self, max_steps: int = 1000) -> List[dict]:
        """
        Convenience runner: execute the simulation until done or max_steps.

        Automatically resets before running.

        Parameters
        ----------
        max_steps : int
            Maximum number of steps to execute (overrides instance default
            only for this run).

        Returns
        -------
        List[dict]
            Full episode history, one dict per timestep (including step 0).
        """
        # Temporarily override max_steps for this run
        original_max = self._max_steps
        self._max_steps = max_steps
        self.reset()

        try:
            while not self._done:
                self.step()
        finally:
            self._max_steps = original_max

        return list(self._history)

    @property
    def state(self) -> SubsystemState:
        """Current true internal state (read-only)."""
        return self._state

    @property
    def history(self) -> List[dict]:
        """Full episode history logged so far (read-only copy)."""
        return list(self._history)

    @property
    def step_count(self) -> int:
        """Number of steps taken since last reset."""
        return self._step_count

    @property
    def done(self) -> bool:
        """Whether the current episode has ended."""
        return self._done

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_observation(self, state: SubsystemState) -> dict:
        """
        Generate the observable telemetry from the true internal state.

        Phase 1: returns true state values (perfect telemetry).

        # Phase 2: replace with noisy / corrupted telemetry per subsystem.
        #           e.g. add Gaussian noise, apply latch-up corruption, etc.

        Returns
        -------
        dict
            Observation dictionary with named telemetry channels.
        """
        return {
            "battery_level": state.battery_level,
            "temperature": state.temperature,
            "cpu_health": state.cpu_health,
            "communication_health": state.communication_health,
        }

    def _log_step(self, obs: dict, done: bool, failure_reason: str) -> None:
        """Append a record to the episode history."""
        record = {
            "step": self._step_count,
            **obs,
            "done": done,
            "failure_reason": failure_reason,
        }
        self._history.append(record)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"StratosEnv("
            f"step={self._step_count}, "
            f"done={self._done}, "
            f"battery={self._state.battery_level:.3f}, "
            f"temp={self._state.temperature:.3f}, "
            f"cpu={self._state.cpu_health:.3f}, "
            f"comms={self._state.communication_health:.3f})"
        )
