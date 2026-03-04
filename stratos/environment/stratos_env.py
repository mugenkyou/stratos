"""
STRATOS — Phase 1 + 2 + 3: Core State Engine + Fault Injection + Action System
stratos_env.py

Phase 3 additions:
  - step(action) now consumed: applies ActionProcessor.apply() between
    fault injection and StateTransition.step()
  - Action effect logged in history and info dict
  - action=None / DO_NOTHING is fully backward-compatible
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
from .actions import ActionType, ActionProcessor, ActionEffect


class StratosEnv:
    """
    Discrete-time satellite subsystem simulation environment.

    Phase 1 + 2 + 3 capabilities
    -----------------------------
    - Deterministic causal state evolution (Phase 1)
    - Pluggable stochastic fault injection (Phase 2)
    - Telemetry noise (Phase 2, observation-only)
    - Discrete recovery actions (Phase 3)
    - Full history logging with fault and action metadata
    - Gym-compatible reset / step interface

    Parameters
    ----------
    initial_state : SubsystemState, optional
    bounds : StateBounds, optional
    max_steps : int
        Hard upper limit on episode length (default 5000).
    fault_injector : FaultInjector | None
        Phase 2 fault injection engine. None → deterministic Phase 1 behaviour.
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

        # Runtime state
        self._state: SubsystemState = SubsystemState()
        self._step_count: int = 0
        self._done: bool = False
        self._history: List[dict] = []

        self.reset()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def reset(self) -> dict:
        """
        Reset to initial conditions.
        Re-seeds fault injector RNG for reproducibility under fixed seed.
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
        self._log_step(obs, done=False, failure_reason="",
                       fault_event=None, action_effect=None)
        return obs

    def step(self, action=None) -> Tuple[dict, bool, dict]:
        """
        Advance the simulation by one discrete timestep.

        Step sequence (Phase 1 + 2 + 3)
        ---------------------------------
        1. Fault injection    — radiation perturbs true state   [Phase 2]
        2. Action application — controller intervenes           [Phase 3]
        3. Causal transition  — physics evolves                 [Phase 1]
        4. Failure check                                        [Phase 1]
        5. Observation + telemetry noise                        [Phase 2]

        Parameters
        ----------
        action : ActionType | int | None
            Recovery action to apply. None or 0 → DO_NOTHING.

        Returns
        -------
        observation : dict
        done : bool
        info : dict
            step, failure_reason, done, fault_type, fault_subsystem, action.
        """
        if self._done:
            raise RuntimeError(
                "Episode has ended. Call reset() before stepping again."
            )

        self._step_count += 1

        # --- 1. Fault injection [Phase 2] ---
        fault_event: Optional[FaultEvent] = None
        working_state = self._state

        if self._injector is not None:
            working_state, fault_event = self._injector.sample(
                self._state, self._step_count
            )

        # --- 2. Action application [Phase 3] ---
        # Resolve action: None → DO_NOTHING; coerce numpy int types to Python int
        if action is None:
            resolved_action = ActionType.DO_NOTHING
        elif isinstance(action, ActionType):
            resolved_action = action
        else:
            resolved_action = ActionType(int(action))

        working_state, action_effect = ActionProcessor.apply(
            resolved_action, working_state, self._step_count
        )

        # --- 3. Causal transition [Phase 1 — unchanged] ---
        self._state = StateTransition.step(working_state)

        # --- 4. Failure check ---
        failed, reason = check_failure(self._state, self._bounds)
        timeout = self._step_count >= self._max_steps
        done = failed or timeout

        if timeout and not failed:
            reason = f"MAX_STEPS reached ({self._max_steps})"

        self._done = done

        # --- 5. Observation [Phase 2] ---
        obs = self._get_observation(self._state, fault_event=fault_event)

        self._log_step(obs, done=done, failure_reason=reason,
                       fault_event=fault_event, action_effect=action_effect)

        info = {
            "step":            self._step_count,
            "failure_reason":  reason,
            "done":            done,
            "fault_type":      fault_event.fault_type.name if fault_event else None,
            "fault_subsystem": fault_event.subsystem if fault_event else None,
            "action":          resolved_action.name,
        }
        return obs, done, info

    def run(
        self,
        max_steps: int = 1000,
        policy=None,
    ) -> List[dict]:
        """
        Convenience runner: execute until done or max_steps.

        Parameters
        ----------
        max_steps : int
        policy : callable | None
            Optional policy function: `policy(obs) -> ActionType`.
            None → DO_NOTHING every step.

        Returns
        -------
        List[dict]
            Full episode history.
        """
        original_max = self._max_steps
        self._max_steps = max_steps
        obs = self.reset()

        try:
            while not self._done:
                action = policy(obs) if policy is not None else ActionType.DO_NOTHING
                obs, _, _ = self.step(action)
        finally:
            self._max_steps = original_max

        return list(self._history)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def state(self) -> SubsystemState:
        return self._state

    @property
    def history(self) -> List[dict]:
        return list(self._history)

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def done(self) -> bool:
        return self._done

    @property
    def fault_log(self) -> List[dict]:
        if self._injector is None:
            return []
        return [e.as_dict() for e in self._injector.fault_log]

    @property
    def action_space_size(self) -> int:
        """Number of available discrete actions."""
        return ActionProcessor.action_space_size()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _get_observation(
        self,
        state: SubsystemState,
        fault_event: Optional[FaultEvent] = None,
    ) -> dict:
        """
        Generate observable telemetry.
        Applies telemetry noise when injector samples a CORRUPTION event.
        True state is never modified here.
        """
        obs = {
            "battery_level":        state.battery_level,
            "temperature":          state.temperature,
            "cpu_health":           state.cpu_health,
            "communication_health": state.communication_health,
        }

        if self._injector is not None:
            noise = self._injector.get_telemetry_noise(self._step_count)
            if noise is not None:
                obs = {k: _clamp(obs[k] + noise.get(k, 0.0)) for k in obs}

        return obs

    def _log_step(
        self,
        obs: dict,
        done: bool,
        failure_reason: str,
        fault_event: Optional[FaultEvent],
        action_effect: Optional[ActionEffect],
    ) -> None:
        record = {
            "step":              self._step_count,
            **obs,
            "done":              done,
            "failure_reason":    failure_reason,
            # Fault metadata
            "fault_type":        fault_event.fault_type.name if fault_event else None,
            "fault_subsystem":   fault_event.subsystem      if fault_event else None,
            "fault_magnitude":   fault_event.magnitude      if fault_event else None,
            # Action metadata
            "action":            action_effect.action_type.name if action_effect else None,
            "action_delta_battery":  action_effect.delta_battery     if action_effect else None,
            "action_delta_temp":     action_effect.delta_temperature  if action_effect else None,
            "action_delta_cpu":      action_effect.delta_cpu          if action_effect else None,
            "action_delta_comms":    action_effect.delta_comms        if action_effect else None,
        }
        self._history.append(record)

    # ------------------------------------------------------------------
    # Dunder helpers
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"StratosEnv("
            f"step={self._step_count}, done={self._done}, "
            f"battery={self._state.battery_level:.3f}, "
            f"temp={self._state.temperature:.3f}, "
            f"cpu={self._state.cpu_health:.3f}, "
            f"comms={self._state.communication_health:.3f})"
        )
