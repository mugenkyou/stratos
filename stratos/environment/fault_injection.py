"""
STRATOS — Phase 2: Radiation Fault Injection Layer
fault_injection.py

Provides stochastic, seed-controlled fault injection that integrates
with the Phase 1 Core State Engine. Faults modify the true state
*before* the causal transition equations run, so all cascading effects
propagate naturally through existing Phase 1 logic.

Fault cycle per timestep (inside StratosEnv.step):
    1. FaultInjector.sample(state, step)
       → applies at most one true-state fault (SEU or LATCH_UP)
       → records a TELEMETRY_CORRUPTION event if rolled (obs-only)
    2. StateTransition.step(perturbed_state)   [Phase 1 — unchanged]
    3. check_failure(...)                       [Phase 1 — unchanged]
    4. _get_observation(state, fault_event)
       → adds bounded noise when TELEMETRY_CORRUPTION is active

No RL, no actions, no reward functions.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .state_model import SubsystemState, _clamp


# ---------------------------------------------------------------------------
# Fault taxonomy
# ---------------------------------------------------------------------------

class FaultType(enum.Enum):
    SEU                  = "SEU"
    LATCH_UP             = "LATCH_UP"
    TELEMETRY_CORRUPTION = "TELEMETRY_CORRUPTION"


# ---------------------------------------------------------------------------
# Fault event record
# ---------------------------------------------------------------------------

@dataclass
class FaultEvent:
    """
    Immutable log record of a single fault occurrence.

    Attributes
    ----------
    fault_type  : FaultType — which fault fired
    step        : int       — simulation timestep
    subsystem   : str       — primary affected subsystem label
    magnitude   : float     — sampled intensity (0–1 normalised)
    """

    fault_type: FaultType
    step: int
    subsystem: str
    magnitude: float

    def as_dict(self) -> dict:
        return {
            "fault_type":  self.fault_type.value,
            "step":        self.step,
            "subsystem":   self.subsystem,
            "magnitude":   round(self.magnitude, 6),
        }


# ---------------------------------------------------------------------------
# Radiation profile — probability & magnitude configuration
# ---------------------------------------------------------------------------

@dataclass
class RadiationProfile:
    """
    Controls per-fault probabilities and magnitude ranges for one
    radiation intensity scenario. All probability values are per-timestep.

    Parameters
    ----------
    p_seu, p_latchup, p_telemetry : float
        Per-step probability of each fault type being sampled.
    seu_mag_range : (float, float)
        Uniform range for SEU cpu_health impulse drop.
    latchup_drain_range : (float, float)
        Uniform range for extra battery drain on latch-up.
    latchup_heat_range : (float, float)
        Uniform range for temperature spike on latch-up.
    telemetry_noise_max : float
        Maximum absolute noise amplitude per telemetry channel.
    seed : int | None
        RNG seed. Set to an integer for reproducible runs.
    """

    p_seu:               float = 0.05
    p_latchup:           float = 0.02
    p_telemetry:         float = 0.08

    seu_mag_range:       Tuple[float, float] = (0.02, 0.12)
    latchup_drain_range: Tuple[float, float] = (0.04, 0.12)
    latchup_heat_range:  Tuple[float, float] = (0.05, 0.15)
    telemetry_noise_max: float = 0.05

    seed: Optional[int] = None


# ---------------------------------------------------------------------------
# Preset intensity profiles
# ---------------------------------------------------------------------------

INTENSITY_PROFILES: Dict[str, RadiationProfile] = {
    "low": RadiationProfile(
        p_seu=0.01,
        p_latchup=0.005,
        p_telemetry=0.02,
        seu_mag_range=(0.01, 0.06),
        latchup_drain_range=(0.02, 0.06),
        latchup_heat_range=(0.02, 0.07),
        telemetry_noise_max=0.02,
        seed=None,
    ),
    "medium": RadiationProfile(
        p_seu=0.05,
        p_latchup=0.02,
        p_telemetry=0.08,
        seu_mag_range=(0.02, 0.12),
        latchup_drain_range=(0.04, 0.12),
        latchup_heat_range=(0.05, 0.15),
        telemetry_noise_max=0.05,
        seed=None,
    ),
    "high": RadiationProfile(
        p_seu=0.12,
        p_latchup=0.06,
        p_telemetry=0.18,
        seu_mag_range=(0.05, 0.20),
        latchup_drain_range=(0.08, 0.18),
        latchup_heat_range=(0.10, 0.25),
        telemetry_noise_max=0.10,
        seed=None,
    ),
    "storm": RadiationProfile(
        # Solar particle event / worst-case SAA pass.
        # SEU/latchup rates ~2x high-radiation; telemetry severely corrupted.
        p_seu=0.25,
        p_latchup=0.12,
        p_telemetry=0.35,
        seu_mag_range=(0.10, 0.30),
        latchup_drain_range=(0.12, 0.25),
        latchup_heat_range=(0.15, 0.35),
        telemetry_noise_max=0.25,
        seed=None,
    ),
}


# ---------------------------------------------------------------------------
# Fault injector
# ---------------------------------------------------------------------------

class FaultInjector:
    """
    Stochastic, seed-controlled fault injection engine.

    Usage
    -----
    injector = FaultInjector(INTENSITY_PROFILES["medium"])
    injector.reset()                          # call at episode start
    perturbed_state, event = injector.sample(state, step=t)
    noise = injector.get_telemetry_noise(step=t)

    Parameters
    ----------
    profile : RadiationProfile
        Probability and magnitude configuration.
    """

    def __init__(self, profile: RadiationProfile) -> None:
        self._profile = profile
        self._rng: np.random.Generator = self._make_rng()
        self._fault_log: List[FaultEvent] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Re-seed the RNG and clear the fault log. Call at episode start."""
        self._rng = self._make_rng()
        self._fault_log = []

    def sample(
        self,
        state: SubsystemState,
        step: int,
    ) -> Tuple[SubsystemState, Optional[FaultEvent]]:
        """
        Sample fault events for this timestep and apply true-state mutations.

        Priority order (at most one true-state fault fires per step):
            LATCH_UP > SEU

        TELEMETRY_CORRUPTION is handled separately via get_telemetry_noise().

        Parameters
        ----------
        state : SubsystemState
            Current true state (will be copied, not mutated).
        step : int
            Current simulation timestep (used in FaultEvent log).

        Returns
        -------
        (perturbed_state, fault_event)
            perturbed_state — modified copy of state (or original if no fault)
            fault_event     — FaultEvent if a true-state fault fired, else None
        """
        p = self._profile

        # Roll all faults independently
        roll_latchup = self._rng.random() < p.p_latchup
        roll_seu     = self._rng.random() < p.p_seu

        event: Optional[FaultEvent] = None
        new_state = SubsystemState(
            battery_level=state.battery_level,
            temperature=state.temperature,
            cpu_health=state.cpu_health,
            communication_health=state.communication_health,
        )

        # Apply highest-priority true-state fault
        if roll_latchup:
            new_state, event = self._apply_latchup(new_state, step)
        elif roll_seu:
            new_state, event = self._apply_seu(new_state, step)

        if event:
            self._fault_log.append(event)

        return new_state, event

    def get_telemetry_noise(self, step: int) -> Optional[Dict[str, float]]:
        """
        Sample sensor-level noise for this timestep.

        Returns a dict of {channel: noise_delta} if telemetry corruption
        fires, or None otherwise. True state is never modified here.

        Parameters
        ----------
        step : int
            Current simulation timestep.

        Returns
        -------
        dict | None
        """
        if self._rng.random() >= self._profile.p_telemetry:
            return None

        noise_max = self._profile.telemetry_noise_max
        noise = {
            "battery_level":        float(self._rng.uniform(-noise_max, noise_max)),
            "temperature":          float(self._rng.uniform(-noise_max, noise_max)),
            "cpu_health":           float(self._rng.uniform(-noise_max, noise_max)),
            "communication_health": float(self._rng.uniform(-noise_max, noise_max)),
        }

        event = FaultEvent(
            fault_type=FaultType.TELEMETRY_CORRUPTION,
            step=step,
            subsystem="telemetry",
            magnitude=noise_max,
        )
        self._fault_log.append(event)
        return noise

    @property
    def fault_log(self) -> List[FaultEvent]:
        """All fault events recorded this episode (read-only copy)."""
        return list(self._fault_log)

    @property
    def profile(self) -> RadiationProfile:
        """The active radiation profile."""
        return self._profile

    # ------------------------------------------------------------------
    # Private fault mechanics
    # ------------------------------------------------------------------

    def _apply_seu(
        self,
        state: SubsystemState,
        step: int,
    ) -> Tuple[SubsystemState, FaultEvent]:
        """
        Single Event Upset — direct impulse drop to cpu_health.

        Propagation: reduced cpu_health → comms degrade via Phase 1 equations.
        """
        lo, hi = self._profile.seu_mag_range
        magnitude = float(self._rng.uniform(lo, hi))

        state.cpu_health = _clamp(state.cpu_health - magnitude)

        event = FaultEvent(
            fault_type=FaultType.SEU,
            step=step,
            subsystem="processing",
            magnitude=magnitude,
        )
        return state, event

    def _apply_latchup(
        self,
        state: SubsystemState,
        step: int,
    ) -> Tuple[SubsystemState, FaultEvent]:
        """
        Latch-up — power surge + thermal spike.

        Propagation:
            extra battery drain → faster temp rise next steps (via Phase 1)
            temp spike → CPU degrades sooner (via Phase 1 thermal_excess term)
        """
        d_lo, d_hi = self._profile.latchup_drain_range
        h_lo, h_hi = self._profile.latchup_heat_range

        extra_drain = float(self._rng.uniform(d_lo, d_hi))
        heat_spike  = float(self._rng.uniform(h_lo, h_hi))

        state.battery_level = _clamp(state.battery_level - extra_drain)
        state.temperature   = _clamp(state.temperature   + heat_spike)

        # Magnitude reported as the larger of the two deltas (normalised)
        magnitude = max(extra_drain, heat_spike)

        event = FaultEvent(
            fault_type=FaultType.LATCH_UP,
            step=step,
            subsystem="power+thermal",
            magnitude=magnitude,
        )
        return state, event

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_rng(self) -> np.random.Generator:
        return np.random.default_rng(self._profile.seed)

    def __repr__(self) -> str:
        return (
            f"FaultInjector("
            f"p_seu={self._profile.p_seu}, "
            f"p_latchup={self._profile.p_latchup}, "
            f"p_telemetry={self._profile.p_telemetry}, "
            f"seed={self._profile.seed}, "
            f"faults_logged={len(self._fault_log)})"
        )
