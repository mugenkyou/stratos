"""
STRATOS — Phase 1: Core State Engine
state_model.py -> physics of the satellite

Defines the satellite subsystem state and deterministic transition equations.
No randomness, no fault injection, no RL logic.

Causal chain per timestep:
    Power → Thermal → Processing → Communication
    (Extended Phase 5: + voltage, current, temperatures, cpu_load, memory_integrity)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# State container
# ---------------------------------------------------------------------------

@dataclass
class SubsystemState:
    """
    True internal state of the satellite at a single timestep.

    All float values are normalised to [0.0, 1.0].
    Integer fault flags are exactly 0 or 1.

    Phase 1 (original) fields
    -------------------------
    battery_level        : 1.0 = full, 0.0 = depleted
    temperature          : 0.0 = cold, 1.0 = critical overheat
    cpu_health           : 1.0 = nominal, 0.0 = failed
    communication_health : 1.0 = nominal, 0.0 = lost

    Phase 5 (extended) fields
    -------------------------
    voltage              : regulated bus voltage (normalised)
    current_draw         : load current draw (normalised)
    battery_soc          : battery state-of-charge (closely tracks battery_level)
    cpu_temperature      : CPU die temperature (normalised)
    power_temperature    : power regulator temperature (normalised)
    memory_integrity     : SRAM/flash integrity (1.0 = intact)
    cpu_load             : processor utilisation (normalised)

    Fault flags (set by stratos_env.py, read-only for the agent)
    ------------------------------------------------------------
    seu_flag             : 1 if SEU fired this step, else 0
    latchup_flag         : 1 if LATCH_UP fired this step, else 0
    thermal_fault_flag   : 1 if temperature exceeded thermal limit, else 0
    memory_fault_flag    : 1 if memory_integrity below threshold, else 0
    power_fault_flag     : 1 if battery_level below critical, else 0
    recent_fault_count   : faults in last 10 steps / 10 (range [0, 1])
    """

    # --- Phase 1 ---
    battery_level:        float = 1.0
    temperature:          float = 0.2
    cpu_health:           float = 1.0
    communication_health: float = 1.0

    # --- Phase 5: extended physical state ---
    voltage:              float = 0.85
    current_draw:         float = 0.40
    battery_soc:          float = 0.90
    cpu_temperature:      float = 0.30
    power_temperature:    float = 0.25
    memory_integrity:     float = 1.00
    cpu_load:             float = 0.30

    # --- Phase 5: fault flags (int 0/1, set by stratos_env) ---
    seu_flag:             int   = 0
    latchup_flag:         int   = 0
    thermal_fault_flag:   int   = 0
    memory_fault_flag:    int   = 0
    power_fault_flag:     int   = 0
    recent_fault_count:   float = 0.0

    def clamp_all(self) -> "SubsystemState":
        """Return a new state with all float variables clamped to [0, 1].
        Integer flags are forced to exactly 0 or 1."""
        return SubsystemState(
            # Phase 1
            battery_level=        _clamp(self.battery_level),
            temperature=          _clamp(self.temperature),
            cpu_health=           _clamp(self.cpu_health),
            communication_health= _clamp(self.communication_health),
            # Phase 5 physical
            voltage=              _clamp(self.voltage),
            current_draw=         _clamp(self.current_draw),
            battery_soc=          _clamp(self.battery_soc),
            cpu_temperature=      _clamp(self.cpu_temperature),
            power_temperature=    _clamp(self.power_temperature),
            memory_integrity=     _clamp(self.memory_integrity),
            cpu_load=             _clamp(self.cpu_load),
            # Phase 5 flags (pass-through, already int)
            seu_flag=             int(bool(self.seu_flag)),
            latchup_flag=         int(bool(self.latchup_flag)),
            thermal_fault_flag=   int(bool(self.thermal_fault_flag)),
            memory_fault_flag=    int(bool(self.memory_fault_flag)),
            power_fault_flag=     int(bool(self.power_fault_flag)),
            recent_fault_count=   _clamp(self.recent_fault_count),
        )

    def as_dict(self) -> dict:
        """Return all state fields as a flat dict."""
        return {
            # Phase 1
            "battery_level":        self.battery_level,
            "temperature":          self.temperature,
            "cpu_health":           self.cpu_health,
            "communication_health": self.communication_health,
            # Phase 5 physical
            "voltage":              self.voltage,
            "current_draw":         self.current_draw,
            "battery_soc":          self.battery_soc,
            "cpu_temperature":      self.cpu_temperature,
            "power_temperature":    self.power_temperature,
            "memory_integrity":     self.memory_integrity,
            "cpu_load":             self.cpu_load,
            # Phase 5 flags
            "seu_flag":             self.seu_flag,
            "latchup_flag":         self.latchup_flag,
            "thermal_fault_flag":   self.thermal_fault_flag,
            "memory_fault_flag":    self.memory_fault_flag,
            "power_fault_flag":     self.power_fault_flag,
            "recent_fault_count":   self.recent_fault_count,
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

    battery_critical:    float = 0.10   # below this → power failure
    temperature_max:     float = 0.90   # above this → thermal runaway
    cpu_min:             float = 0.15   # below this → processing failure
    comms_min:           float = 0.10   # below this → comms collapse
    memory_fault_thresh: float = 0.15   # below this → memory_fault_flag = 1


# ---------------------------------------------------------------------------
# Transition equations
# ---------------------------------------------------------------------------

class StateTransition:
    """
    Deterministic, single-step state update engine.

    All coefficients are defined as class constants for easy tuning.

    Phase 1 causal chain:
        1. Power   — battery drains at a fixed rate
        2. Thermal — temperature rises as battery depletes
        3. CPU     — health degrades under high temperature
        4. Comms   — health degrades when CPU falls below critical

    Phase 5 additions (run after Phase 1 chain):
        5. Voltage        — tracks battery_level with lag + noise
        6. Current draw   — correlated with cpu_load + noise
        7. Battery SOC    — closely shadows battery_level with noise
        8. CPU temperature — coupled to cpu_load and ambient temperature
        9. Power temperature — coupled to current_draw and temperature
       10. Memory integrity — degrades slowly under high temperature
       11. CPU load        — mean-reverts to nominal + noise

    Small Gaussian noise epsilon ~ N(0, NOISE_STD) is added to each
    Phase 5 variable to simulate stochastic physics. The RNG is seeded
    at construction time for reproducibility.

    Note: fault flags (seu_flag, latchup_flag, etc.) are NOT set here.
    They are set by stratos_env.py which has fault injection context.
    """

    # --- Phase 1 Power coefficients ---
    POWER_DRAW_RATE: float = 0.002

    # --- Phase 1 Thermal coefficients ---
    HEAT_GAIN:    float = 0.030
    COOLING_RATE: float = 0.005

    # --- Phase 1 CPU coefficients ---
    THERMAL_STRESS_COEFFICIENT: float = 0.015
    SAFE_TEMP_THRESHOLD:        float = 0.55

    # --- Phase 1 Communication coefficients ---
    COMM_DEGRADATION_COEFFICIENT: float = 0.020
    CPU_CRITICAL_THRESHOLD:       float = 0.45

    # --- Phase 5 coefficients ---
    NOISE_STD:            float = 0.010   # Gaussian noise std for all Phase 5 vars

    # Voltage tracks battery_level with a gain and slow lag
    VOLTAGE_BATTERY_GAIN: float = 0.70    # fraction of battery_level that drives voltage
    VOLTAGE_NOMINAL:      float = 0.85    # nominal voltage at full battery
    VOLTAGE_LAG:          float = 0.05    # voltage change rate (first-order lag)

    # Current draw correlates with cpu_load
    CURRENT_CPU_GAIN:     float = 0.50
    CURRENT_BASE:         float = 0.20    # idle base current

    # Battery SOC shadows battery_level
    SOC_TRACK_RATE:       float = 0.10    # convergence rate toward battery_level

    # CPU temperature coupled to cpu_load and ambient temperature
    CPU_TEMP_LOAD_GAIN:   float = 0.15
    CPU_TEMP_AMBIENT_GAIN:float = 0.10
    CPU_TEMP_COOLING:     float = 0.008

    # Power temperature coupled to current_draw and ambient temperature
    PWR_TEMP_CURRENT_GAIN:float = 0.12
    PWR_TEMP_AMBIENT_GAIN:float = 0.08
    PWR_TEMP_COOLING:     float = 0.006

    # Memory integrity degrades slowly under high temperature
    MEMORY_TEMP_THRESH:   float = 0.70    # temperature above which memory degrades
    MEMORY_DEGRADE_RATE:  float = 0.005

    # CPU load mean-reverts to a nominal value
    CPU_LOAD_NOMINAL:     float = 0.30
    CPU_LOAD_REVERT_RATE: float = 0.05

    @classmethod
    def step(
        cls,
        state: SubsystemState,
        rng: "np.random.Generator | None" = None,
    ) -> SubsystemState:
        """
        Advance state by one discrete timestep.

        Parameters
        ----------
        state : SubsystemState
            The current true state.
        rng : np.random.Generator | None
            Seeded random generator for Phase 5 noise. If None, a default
            generator is used (non-reproducible).

        Returns
        -------
        SubsystemState
            The next state (all variables clamped to [0, 1]).
        """
        if rng is None:
            # No-seed env: no Gaussian noise → fully deterministic (Phase 1 behaviour)
            def noise() -> float:
                return 0.0
        else:
            def noise() -> float:
                return float(rng.normal(0.0, cls.NOISE_STD))

        # ------------------------------------------------------------------
        # Phase 1: deterministic causal chain
        # ------------------------------------------------------------------

        # 1. Power
        new_battery = state.battery_level - cls.POWER_DRAW_RATE

        # 2. Thermal
        heat = cls.HEAT_GAIN * (1.0 - new_battery)
        new_temperature = state.temperature + heat - cls.COOLING_RATE

        # 3. CPU health
        thermal_excess = max(0.0, new_temperature - cls.SAFE_TEMP_THRESHOLD)
        new_cpu = state.cpu_health - cls.THERMAL_STRESS_COEFFICIENT * thermal_excess

        # 4. Communication
        cpu_deficit = max(0.0, cls.CPU_CRITICAL_THRESHOLD - new_cpu)
        new_comms = state.communication_health - cls.COMM_DEGRADATION_COEFFICIENT * cpu_deficit

        # ------------------------------------------------------------------
        # Phase 5: extended physical variables (with Gaussian noise)
        # ------------------------------------------------------------------

        # 5. Voltage — first-order lag toward nominal * battery_level
        voltage_target = cls.VOLTAGE_NOMINAL * new_battery / max(new_battery, 0.01)
        # Simpler: voltage ≈ battery-weighted nominal
        voltage_target = cls.VOLTAGE_NOMINAL * (0.3 + 0.7 * new_battery)
        new_voltage = state.voltage + cls.VOLTAGE_LAG * (voltage_target - state.voltage) + noise()

        # 6. Current draw — driven by cpu_load
        current_target = cls.CURRENT_BASE + cls.CURRENT_CPU_GAIN * state.cpu_load
        new_current = current_target + noise()

        # 7. Battery SOC — tracks battery_level with noise
        new_soc = state.battery_soc + cls.SOC_TRACK_RATE * (new_battery - state.battery_soc) + noise()

        # 8. CPU temperature — driven by cpu_load and ambient temperature
        cpu_temp_rise = cls.CPU_TEMP_LOAD_GAIN * state.cpu_load + cls.CPU_TEMP_AMBIENT_GAIN * new_temperature
        new_cpu_temp = state.cpu_temperature + cpu_temp_rise - cls.CPU_TEMP_COOLING + noise()

        # 9. Power temperature — driven by current and ambient
        pwr_temp_rise = cls.PWR_TEMP_CURRENT_GAIN * new_current + cls.PWR_TEMP_AMBIENT_GAIN * new_temperature
        new_pwr_temp = state.power_temperature + pwr_temp_rise - cls.PWR_TEMP_COOLING + noise()

        # 10. Memory integrity — degrades slowly when temperature is high
        mem_temp_excess = max(0.0, new_temperature - cls.MEMORY_TEMP_THRESH)
        new_memory = state.memory_integrity - cls.MEMORY_DEGRADE_RATE * mem_temp_excess + noise()

        # 11. CPU load — mean-reverts toward nominal
        new_cpu_load = state.cpu_load + cls.CPU_LOAD_REVERT_RATE * (cls.CPU_LOAD_NOMINAL - state.cpu_load) + noise()

        # ------------------------------------------------------------------
        # Flags default to 0; set by stratos_env based on fault context
        # ------------------------------------------------------------------
        return SubsystemState(
            # Phase 1
            battery_level=        new_battery,
            temperature=          new_temperature,
            cpu_health=           new_cpu,
            communication_health= new_comms,
            # Phase 5 physical
            voltage=              new_voltage,
            current_draw=         new_current,
            battery_soc=          new_soc,
            cpu_temperature=      new_cpu_temp,
            power_temperature=    new_pwr_temp,
            memory_integrity=     new_memory,
            cpu_load=             new_cpu_load,
            # Flags reset to 0 here; stratos_env sets them after StateTransition
            seu_flag=             0,
            latchup_flag=         0,
            thermal_fault_flag=   0,
            memory_fault_flag=    0,
            power_fault_flag=     0,
            recent_fault_count=   state.recent_fault_count,  # carried over; updated in stratos_env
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
