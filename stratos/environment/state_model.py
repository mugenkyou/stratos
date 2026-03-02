"""
STRATOS — Phase 1: Core State Engine
state_model.py

Defines the satellite subsystem state and deterministic transition equations.
No randomness, no fault injection, no RL logic.

Causal chain per timestep:
    Power → Thermal → Processing → Communication
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


# ---------------------------------------------------------------------------
# State container
# ---------------------------------------------------------------------------

@dataclass
class SubsystemState:
    """
    True internal state of the satellite at a single timestep.

    All values are normalised to [0.0, 1.0] unless noted otherwise.

    Attributes
    ----------
    battery_level : float
        Fraction of remaining battery capacity. 1.0 = full, 0.0 = depleted.
    temperature : float
        Normalised thermal load. 0.0 = cold, 1.0 = critical overheat.
    cpu_health : float
        Processing subsystem integrity. 1.0 = nominal, 0.0 = failed.
    communication_health : float
        Communication link reliability. 1.0 = nominal, 0.0 = lost.
    """

    battery_level: float = 1.0
    temperature: float = 0.2
    cpu_health: float = 1.0
    communication_health: float = 1.0

    def clamp_all(self) -> "SubsystemState":
        """Return a new state with all variables clamped to [0, 1]."""
        return SubsystemState(
            battery_level=_clamp(self.battery_level),
            temperature=_clamp(self.temperature),
            cpu_health=_clamp(self.cpu_health),
            communication_health=_clamp(self.communication_health),
        )

    def as_dict(self) -> dict:
        return {
            "battery_level": self.battery_level,
            "temperature": self.temperature,
            "cpu_health": self.cpu_health,
            "communication_health": self.communication_health,
        }


# ---------------------------------------------------------------------------
# Failure thresholds
# ---------------------------------------------------------------------------

@dataclass
class StateBounds:
    """
    Critical / safe thresholds used to detect failure conditions.

    These are intentionally separate from the state so they can be
    configured per-scenario in later phases.
    """

    battery_critical: float = 0.10   # below this → power failure
    temperature_max: float = 0.90    # above this → thermal runaway
    cpu_min: float = 0.15            # below this → processing failure
    comms_min: float = 0.10          # below this → comms collapse


# ---------------------------------------------------------------------------
# Transition equations
# ---------------------------------------------------------------------------

class StateTransition:
    """
    Deterministic, single-step state update engine.

    All coefficients are defined as class constants for easy tuning.
    The update follows the defined causal chain:
        1. Power   — battery drains at a fixed rate
        2. Thermal — temperature rises as battery depletes (less power regulation)
        3. CPU     — health degrades under sustained high temperature
        4. Comms   — health degrades when CPU falls below a critical threshold

    No randomness is introduced in Phase 1.
    """

    # --- Power coefficients ---
    POWER_DRAW_RATE: float = 0.002
    """Fraction of battery capacity consumed per timestep."""

    # --- Thermal coefficients ---
    HEAT_GAIN: float = 0.030
    """Rate at which depleted battery increases temperature.
    Represents less efficient power regulation as battery drops.
    Net temperature rise begins when: HEAT_GAIN * (1 - battery) > COOLING_RATE
    i.e. when battery < 1 - COOLING_RATE / HEAT_GAIN ≈ 0.83."""
    COOLING_RATE: float = 0.005
    """Passive heat dissipation per timestep."""

    # --- CPU coefficients ---
    THERMAL_STRESS_COEFFICIENT: float = 0.015
    """Rate of CPU degradation per unit of temperature above safe threshold."""
    SAFE_TEMP_THRESHOLD: float = 0.55
    """Normalised temperature below which CPU suffers no degradation."""

    # --- Communication coefficients ---
    COMM_DEGRADATION_COEFFICIENT: float = 0.020
    """Rate of comms degradation per unit of CPU health below critical threshold."""
    CPU_CRITICAL_THRESHOLD: float = 0.45
    """CPU health below which communication stability begins to degrade."""

    @classmethod
    def step(cls, state: SubsystemState) -> SubsystemState:
        """
        Advance state by one discrete timestep.

        Parameters
        ----------
        state : SubsystemState
            The current true state.

        Returns
        -------
        SubsystemState
            The next state (all variables clamped to [0, 1]).
        """

        # 1. Power — battery drains uniformly
        new_battery = state.battery_level - cls.POWER_DRAW_RATE

        # 2. Thermal — temperature rises as battery depletes, offset by cooling
        #    heat_gain scales with (1 - battery) so near-depletion is most stressful
        heat = cls.HEAT_GAIN * (1.0 - new_battery)
        new_temperature = state.temperature + heat - cls.COOLING_RATE

        # 3. CPU — degrades only when temperature exceeds the safe threshold
        thermal_excess = max(0.0, new_temperature - cls.SAFE_TEMP_THRESHOLD)
        new_cpu = state.cpu_health - cls.THERMAL_STRESS_COEFFICIENT * thermal_excess

        # 4. Communication — degrades only when CPU health falls below critical
        cpu_deficit = max(0.0, cls.CPU_CRITICAL_THRESHOLD - new_cpu)
        new_comms = state.communication_health - cls.COMM_DEGRADATION_COEFFICIENT * cpu_deficit

        return SubsystemState(
            battery_level=new_battery,
            temperature=new_temperature,
            cpu_health=new_cpu,
            communication_health=new_comms,
        ).clamp_all()


# ---------------------------------------------------------------------------
# Failure detection
# ---------------------------------------------------------------------------

def check_failure(
    state: SubsystemState,
    bounds: StateBounds,
) -> Tuple[bool, str]:
    """
    Evaluate all failure conditions against the current state.

    Checks are ordered by severity / causal priority.

    Parameters
    ----------
    state : SubsystemState
    bounds : StateBounds

    Returns
    -------
    (failed, reason) : (bool, str)
        failed=True and a human-readable reason string if any threshold is
        breached, otherwise (False, '').
    """

    if state.battery_level < bounds.battery_critical:
        return True, (
            f"POWER FAILURE — battery_level={state.battery_level:.4f} "
            f"below critical threshold {bounds.battery_critical}"
        )

    if state.temperature > bounds.temperature_max:
        return True, (
            f"THERMAL RUNAWAY — temperature={state.temperature:.4f} "
            f"exceeds safe limit {bounds.temperature_max}"
        )

    if state.cpu_health < bounds.cpu_min:
        return True, (
            f"PROCESSING FAILURE — cpu_health={state.cpu_health:.4f} "
            f"below operational threshold {bounds.cpu_min}"
        )

    if state.communication_health < bounds.comms_min:
        return True, (
            f"COMMS COLLAPSE — communication_health={state.communication_health:.4f} "
            f"below minimum {bounds.comms_min}"
        )

    return False, ""


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp value to [lo, hi]."""
    return max(lo, min(hi, value))
