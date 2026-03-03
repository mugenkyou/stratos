"""
STRATOS — Phase 1 + 2: Core State Engine + Fault Injection Layer
stratos_env.py

Main simulation environment runner. Provides a Gym-compatible reset/step
interface without requiring gym as a dependency.

Phase 2 additions:
  - Optional FaultInjector plugged in at __init__
  - Fault injection occurs before StateTransition.step() each tick
  - _get_observation() applies telemetry noise when corruption is active
  - History and info dict include fault metadata

Future phases will:
  - Wrap this class in gym.Env
  - Receive and apply recovery actions
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .state_model import (
    SubsystemState,
    StateBounds,
    StateTransition,
    check_failure,
    _clamp,
)
from .fault_injection import FaultInjector, FaultEvent, FaultType


class StratosEnv:
    """
    Discrete-time satellite subsystem simulation environment.

    Phase 1 + 2 capabilities
    ------------------------
    - Deterministic causal state evolution (Phase 1)
    - Pluggable stochastic fault injection (Phase 2)
    - Telemetry noise (Phase 2, observation-only)
    - Full history logging with fault metadata
    - Gym-compatible reset / step interface

    Parameters
    ----------
    initial_state : SubsystemState, optional
        Override default initial conditions.
    bounds : StateBounds, optional
        Override default failure thresholds.
    max_steps : int
        Hard upper limit on episode length (default 5000).
    fault_injector : FaultInjector | None
        Phase 2 fault injection engine. Pass None (default) for
        deterministic Phase 1 behaviour.
    """

    def __init__(
        self,
        initial_state: Optional[SubsystemState] = None,
        bounds: Optional[StateBounds] = None,
        max_steps: int = 5000,
        fault_injector: Optional[FaultInjector] = None,
    ) -> None:
        self._initial_state: SubsystemState = initial_state or SubsystemState()
        self._bounds: StateBounds = bounds or StateBounds()
        self._max_steps: int = max_steps
        self._injector: Optional[FaultInjector] = fault_injector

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

        Resets the fault injector RNG if one is attached, ensuring
        reproducibility under a fixed seed.

        Returns
        -------
        dict
            Initial observation.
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

        if self._injector is not None:
            self._injector.reset()

        obs = self._get_observation(self._state, fault_event=None)
        self._log_step(obs, done=False, failure_reason="", fault_event=None)
        return obs

    def step(self, action=None) -> Tuple[dict, bool, dict]:
        """
        Advance the simulation by one discrete timestep.

        Step sequence
        -------------
        1. Fault injection (Phase 2) — modifies true state before transition
        2. Causal state transition (Phase 1)
        3. Failure condition check
        4. Observation generation (applies telemetry noise if active)
        5. History logging

        Parameters
        ----------
        action : any, optional
            Reserved for Phase 3 recovery actions. Ignored for now.

        Returns
        -------
        observation : dict
            Observed satellite telemetry (may include noise if corrupted).
        done : bool
            True if a failure condition triggered or max_steps reached.
        info : dict
            step, failure_reason, done, fault_type, fault_subsystem.

        Raises
        ------
        RuntimeError
            If called after episode end without reset().
        """
        if self._done:
            raise RuntimeError(
                "Episode has ended. Call reset() before stepping again."
            )

        self._step_count += 1

        # --- 1. Fault injection (Phase 2) ---
        fault_event: Optional[FaultEvent] = None
        working_state = self._state

        if self._injector is not None:
            working_state, fault_event = self._injector.sample(
                self._state, self._step_count
            )

        # --- 2. Causal transition (Phase 1, unchanged) ---
        self._state = StateTransition.step(working_state)

        # --- 3. Failure check ---
        failed, reason = check_failure(self._state, self._bounds)
        timeout = self._step_count >= self._max_steps
        done = failed or timeout

        if timeout and not failed:
            reason = f"MAX_STEPS reached ({self._max_steps})"

        self._done = done

        # --- 4. Observation (telemetry noise applied here) ---
        obs = self._get_observation(self._state, fault_event=fault_event)

        # --- 5. Log ---
        self._log_step(obs, done=done, failure_reason=reason, fault_event=fault_event)

        info = {
            "step":            self._step_count,
            "failure_reason":  reason,
            "done":            done,
            "fault_type":      fault_event.fault_type.name if fault_event else None,
            "fault_subsystem": fault_event.subsystem if fault_event else None,
        }
        return obs, done, info

    def run(self, max_steps: int = 1000) -> List[dict]:
        """
        Convenience runner: execute until done or max_steps.

        Automatically resets before running.

        Returns
        -------
        List[dict]
            Full episode history (step 0 included).
        """
        original_max = self._max_steps
        self._max_steps = max_steps
        self.reset()

        try:
            while not self._done:
                self.step()
        finally:
            self._max_steps = original_max

        return list(self._history)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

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

    @property
    def fault_log(self) -> List[dict]:
        """All fault events this episode as dicts (empty if no injector)."""
        if self._injector is None:
            return []
        return [e.as_dict() for e in self._injector.fault_log]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_observation(
        self,
        state: SubsystemState,
        fault_event: Optional[FaultEvent] = None,
    ) -> dict:
        """
        Generate observable telemetry from the true internal state.

        If a TELEMETRY_CORRUPTION event is active this step, bounded noise
        is sampled from the injector and added to the observation.
        The true state (`self._state`) is never modified here.

        Phase 3: additional sensor model layers go here.
        """
        obs = {
            "battery_level":        state.battery_level,
            "temperature":          state.temperature,
            "cpu_health":           state.cpu_health,
            "communication_health": state.communication_health,
        }

        # Apply telemetry noise if injector active
        if self._injector is not None:
            noise = self._injector.get_telemetry_noise(self._step_count)
            if noise is not None:
                obs = {
                    k: _clamp(obs[k] + noise.get(k, 0.0))
                    for k in obs
                }

        return obs

    def _log_step(
        self,
        obs: dict,
        done: bool,
        failure_reason: str,
        fault_event: Optional[FaultEvent],
    ) -> None:
        """Append a record to the episode history."""
        record = {
            "step":            self._step_count,
            **obs,
            "done":            done,
            "failure_reason":  failure_reason,
            "fault_type":      fault_event.fault_type.name if fault_event else None,
            "fault_subsystem": fault_event.subsystem if fault_event else None,
            "fault_magnitude": fault_event.magnitude if fault_event else None,
        }
        self._history.append(record)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        injector_label = (
            repr(self._injector) if self._injector else "None"
        )
        return (
            f"StratosEnv("
            f"step={self._step_count}, "
            f"done={self._done}, "
            f"battery={self._state.battery_level:.3f}, "
            f"temp={self._state.temperature:.3f}, "
            f"cpu={self._state.cpu_health:.3f}, "
            f"comms={self._state.communication_health:.3f}, "
            f"injector={injector_label})"
        )
