"""
STRATOS — Phase 3: Action and Intervention System
actions.py

Defines the discrete action space and deterministic action application logic.
Actions modify true internal state AFTER fault injection and BEFORE causal
transition — so all downstream effects propagate through Phase 1 equations.

Step cycle position:
    1. FaultInjector.sample(state, t)       [Phase 2]
    2. ActionProcessor.apply(action, state)  [Phase 3 — THIS MODULE]
    3. StateTransition.step(state)           [Phase 1]
    4. check_failure(...)
    5. _get_observation()

Design principles:
  - ActionProcessor is stateless and pure (no RNG, no side effects).
  - No action is universally optimal — each carries a physical trade-off.
  - All deltas are applied then clamped; no action can directly clear a failure.
  - No reward functions, no RL logic.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Tuple

from .state_model import SubsystemState, _clamp


# ---------------------------------------------------------------------------
# Action taxonomy
# ---------------------------------------------------------------------------

class ActionType(enum.IntEnum):
    """
    Discrete recovery actions available to a controller.

    IntEnum allows actions to be passed as integers (compatible with
    future gym Discrete space), while still named for readability.
    """
    DO_NOTHING   = 0
    REDUCE_LOAD  = 1
    RESET_CPU    = 2
    COOLING_MODE = 3


# ---------------------------------------------------------------------------
# Action effect record
# ---------------------------------------------------------------------------

@dataclass
class ActionEffect:
    """
    Logged record of what an action applied to the true state.

    All delta values are the raw amounts added to each variable
    (may be negative). The resulting state is clamped to [0, 1]
    by ActionProcessor before returning.

    Attributes
    ----------
    action_type      : ActionType
    step             : int
    delta_battery    : float
    delta_temperature: float
    delta_cpu        : float
    delta_comms      : float
    """

    action_type:       ActionType
    step:              int
    delta_battery:     float
    delta_temperature: float
    delta_cpu:         float
    delta_comms:       float

    def as_dict(self) -> dict:
        return {
            "action":               self.action_type.name,
            "step":                 self.step,
            "delta_battery":        round(self.delta_battery,    6),
            "delta_temperature":    round(self.delta_temperature, 6),
            "delta_cpu":            round(self.delta_cpu,         6),
            "delta_comms":          round(self.delta_comms,       6),
        }


# ---------------------------------------------------------------------------
# Action coefficients
# ---------------------------------------------------------------------------

class _Coefficients:
    """
    Named constants for every action delta.
    Centralised here so tuning never touches application logic.

    Trade-off summary
    -----------------
    REDUCE_LOAD  : Mild thermal relief + slight CPU recovery.
                   Costs a small amount of battery.
                   Best choice when temperature is creeping up.

    RESET_CPU    : Strong CPU health restoration.
                   Causes a temporary communication dip and battery spike.
                   Wrong choice when comms are already near-critical.

    COOLING_MODE : Aggressive temperature reduction.
                   Highest battery cost per step.
                   Wrong choice when battery is already low.
    """

    # REDUCE_LOAD
    RL_BATTERY_COST:    float = -0.005   # small extra battery draw
    RL_TEMP_REDUCTION:  float = -0.080   # sheds heat from reduced compute
    RL_CPU_RECOVERY:    float = +0.040   # reduced load → partial cpu stability
    RL_COMMS_DELTA:     float =  0.000   # comms unaffected

    # RESET_CPU
    RC_BATTERY_COST:    float = -0.015   # reboot power spike
    RC_TEMP_DELTA:      float =  0.000   # no direct thermal effect
    RC_CPU_RECOVERY:    float = +0.200   # strong restoration
    RC_COMMS_PENALTY:   float = -0.100   # brief link disruption during reboot

    # COOLING_MODE
    CM_BATTERY_COST:    float = -0.010   # cooling hardware draws power
    CM_TEMP_REDUCTION:  float = -0.120   # aggressive heat extraction
    CM_CPU_DELTA:       float =  0.000   # no direct cpu effect
    CM_COMMS_DELTA:     float =  0.000   # comms unaffected


# ---------------------------------------------------------------------------
# Action processor
# ---------------------------------------------------------------------------

class ActionProcessor:
    """
    Stateless, deterministic action application engine.

    Usage
    -----
    new_state, effect = ActionProcessor.apply(action, state, step=t)

    The returned state has all variables clamped to [0, 1].
    No action can directly move a failed variable back above its
    critical threshold in a single step if it is at 0.0 — the
    causal equations govern the recovery trajectory from there.
    """

    @classmethod
    def apply(
        cls,
        action: ActionType,
        state:  SubsystemState,
        step:   int = 0,
    ) -> Tuple[SubsystemState, ActionEffect]:
        """
        Apply a recovery action to the true satellite state.

        Parameters
        ----------
        action : ActionType
            The action to apply.
        state : SubsystemState
            Current true state (will be copied, not mutated).
        step : int
            Current simulation timestep (recorded in ActionEffect).

        Returns
        -------
        (new_state, effect) : (SubsystemState, ActionEffect)
        """
        # Resolve int → ActionType for gym compatibility
        if isinstance(action, int):
            action = ActionType(action)

        if action is None or action == ActionType.DO_NOTHING:
            return cls._do_nothing(state, step)
        elif action == ActionType.REDUCE_LOAD:
            return cls._reduce_load(state, step)
        elif action == ActionType.RESET_CPU:
            return cls._reset_cpu(state, step)
        elif action == ActionType.COOLING_MODE:
            return cls._cooling_mode(state, step)
        else:
            raise ValueError(f"Unknown action: {action!r}")

    # ------------------------------------------------------------------
    # Individual action implementations
    # ------------------------------------------------------------------

    @classmethod
    def _do_nothing(
        cls,
        state: SubsystemState,
        step:  int,
    ) -> Tuple[SubsystemState, ActionEffect]:
        """No intervention. State is returned unchanged."""
        new_state = SubsystemState(
            battery_level=state.battery_level,
            temperature=state.temperature,
            cpu_health=state.cpu_health,
            communication_health=state.communication_health,
        )
        effect = ActionEffect(
            action_type=ActionType.DO_NOTHING,
            step=step,
            delta_battery=0.0,
            delta_temperature=0.0,
            delta_cpu=0.0,
            delta_comms=0.0,
        )
        return new_state, effect

    @classmethod
    def _reduce_load(
        cls,
        state: SubsystemState,
        step:  int,
    ) -> Tuple[SubsystemState, ActionEffect]:
        """
        Shed computational load: reduce heat generation and slightly
        stabilise CPU at the cost of a small increase in battery draw.

        Best used: when temperature is climbing but CPU is still healthy.
        Bad choice: when battery is near-critical (extra drain).
        """
        c = _Coefficients
        db = c.RL_BATTERY_COST
        dt = c.RL_TEMP_REDUCTION
        dc = c.RL_CPU_RECOVERY
        dq = c.RL_COMMS_DELTA

        new_state = SubsystemState(
            battery_level=        _clamp(state.battery_level         + db),
            temperature=          _clamp(state.temperature           + dt),
            cpu_health=           _clamp(state.cpu_health            + dc),
            communication_health= _clamp(state.communication_health  + dq),
        )
        effect = ActionEffect(
            action_type=ActionType.REDUCE_LOAD,
            step=step,
            delta_battery=db,
            delta_temperature=dt,
            delta_cpu=dc,
            delta_comms=dq,
        )
        return new_state, effect

    @classmethod
    def _reset_cpu(
        cls,
        state: SubsystemState,
        step:  int,
    ) -> Tuple[SubsystemState, ActionEffect]:
        """
        Partially reboot and restore the CPU subsystem.
        The reboot power spike drains battery, and the link interruption
        temporarily degrades communication health.

        Best used: when CPU health is critically low.
        Bad choice: when communication_health is already near-minimum.
        """
        c = _Coefficients
        db = c.RC_BATTERY_COST
        dt = c.RC_TEMP_DELTA
        dc = c.RC_CPU_RECOVERY
        dq = c.RC_COMMS_PENALTY

        new_state = SubsystemState(
            battery_level=        _clamp(state.battery_level         + db),
            temperature=          _clamp(state.temperature           + dt),
            cpu_health=           _clamp(state.cpu_health            + dc),
            communication_health= _clamp(state.communication_health  + dq),
        )
        effect = ActionEffect(
            action_type=ActionType.RESET_CPU,
            step=step,
            delta_battery=db,
            delta_temperature=dt,
            delta_cpu=dc,
            delta_comms=dq,
        )
        return new_state, effect

    @classmethod
    def _cooling_mode(
        cls,
        state: SubsystemState,
        step:  int,
    ) -> Tuple[SubsystemState, ActionEffect]:
        """
        Activate supplemental cooling hardware to aggressively reduce temperature.
        The cooling hardware draws significant power.

        Best used: when temperature is high and battery is healthy.
        Bad choice: when battery is already depleted — accelerates power failure.
        """
        c = _Coefficients
        db = c.CM_BATTERY_COST
        dt = c.CM_TEMP_REDUCTION
        dc = c.CM_CPU_DELTA
        dq = c.CM_COMMS_DELTA

        new_state = SubsystemState(
            battery_level=        _clamp(state.battery_level         + db),
            temperature=          _clamp(state.temperature           + dt),
            cpu_health=           _clamp(state.cpu_health            + dc),
            communication_health= _clamp(state.communication_health  + dq),
        )
        effect = ActionEffect(
            action_type=ActionType.COOLING_MODE,
            step=step,
            delta_battery=db,
            delta_temperature=dt,
            delta_cpu=dc,
            delta_comms=dq,
        )
        return new_state, effect

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def action_space_size() -> int:
        """Number of discrete actions (for future gym Discrete wrapper)."""
        return len(ActionType)
