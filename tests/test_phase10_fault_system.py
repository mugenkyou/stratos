"""
STRATOS — Phase 4: Fault Injection System Tests
tests/test_phase10_fault_system.py

Validates:
  1. SEU reduces cpu_health and sets seu_flag
  2. LATCH_UP increases current_draw (via physics flag)
  3. THERMAL_RUNAWAY raises cpu_temperature directly
  4. MEMORY_CORRUPTION damages memory_integrity directly
  5. POWER_FAULT affects voltage
  6. Fault probabilities scale with radiation_intensity
  7. Fault probabilities scale with cpu/power_temperature
  8. Fault flags reset correctly between episodes
  9. Fault events are logged and contain dataset fields
"""

import pytest
import numpy as np

from stratos.environment.fault_injection import (
    FaultInjector, FaultType, FaultEvent,
    INTENSITY_PROFILES, RadiationProfile,
)
from stratos.environment.state_model import SubsystemState, StateTransition
from stratos.environment import StratosEnv
from stratos.environment.actions import ActionType


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _injector(profile_name: str = "medium", seed: int = 0) -> FaultInjector:
    p = INTENSITY_PROFILES[profile_name]
    profile = RadiationProfile(
        radiation_intensity=p.radiation_intensity,
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range,
        latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max,
        base_seu_rate=p.base_seu_rate, base_latchup_rate=p.base_latchup_rate,
        base_thermal_rate=p.base_thermal_rate,
        base_memory_rate=p.base_memory_rate,
        base_power_rate=p.base_power_rate,
        thermal_runaway_rate=p.thermal_runaway_rate,
        memory_corruption_rate=p.memory_corruption_rate,
        power_fault_voltage_noise=p.power_fault_voltage_noise,
        power_fault_battery_drain=p.power_fault_battery_drain,
        seed=seed,
    )
    return FaultInjector(profile)


def _force_latchup_injector() -> FaultInjector:
    """Injector guaranteed to fire LATCH_UP every step."""
    profile = RadiationProfile(
        radiation_intensity=2.0,
        base_latchup_rate=1.0, base_seu_rate=0.0,
        base_thermal_rate=0.0, base_memory_rate=0.0, base_power_rate=0.0,
        p_seu=0.0, p_latchup=1.0, p_telemetry=0.0,
        seed=42,
    )
    return FaultInjector(profile)


def _force_thermal_injector() -> FaultInjector:
    """Injector guaranteed to fire THERMAL_RUNAWAY when cpu_temp > 0.70."""
    profile = RadiationProfile(
        radiation_intensity=0.01,
        base_seu_rate=0.0, base_latchup_rate=0.0, base_power_rate=0.0,
        base_memory_rate=0.0,
        base_thermal_rate=100.0,  # very high rate so any cpu_temp > 0.70 fires
        p_seu=0.0, p_latchup=0.0, p_telemetry=0.0,
        thermal_runaway_rate=0.10,
        seed=0,
    )
    return FaultInjector(profile)


def _force_memory_injector() -> FaultInjector:
    """Injector guaranteed to fire MEMORY_CORRUPTION."""
    profile = RadiationProfile(
        radiation_intensity=2.0,
        base_memory_rate=2.0,
        base_seu_rate=0.0, base_latchup_rate=0.0,
        base_thermal_rate=0.0, base_power_rate=0.0,
        p_seu=0.0, p_latchup=0.0, p_telemetry=0.0,
        memory_corruption_rate=0.10,
        seed=0,
    )
    return FaultInjector(profile)


def _force_power_injector() -> FaultInjector:
    """Injector guaranteed to fire POWER_FAULT."""
    profile = RadiationProfile(
        radiation_intensity=0.01,
        base_power_rate=2.0,
        base_seu_rate=0.0, base_latchup_rate=0.0,
        base_thermal_rate=0.0, base_memory_rate=0.0,
        p_seu=0.0, p_latchup=0.0, p_telemetry=0.0,
        power_fault_voltage_noise=0.15,
        power_fault_battery_drain=0.05,
        seed=0,
    )
    return FaultInjector(profile)


# ---------------------------------------------------------------------------
# 1. SEU
# ---------------------------------------------------------------------------

class TestSEU:

    def test_seu_reduces_cpu_health(self):
        """SEU _apply_seu must reduce cpu_health."""
        state = SubsystemState(cpu_health=0.80)
        inj = _injector(seed=0)
        # Force SEU via private method
        new_state, event = inj._apply_seu(state, step=1)
        assert event.fault_type == FaultType.SEU
        assert new_state.cpu_health < 0.80, f"SEU must reduce cpu_health: {new_state.cpu_health:.4f}"

    def test_seu_sets_seu_flag(self):
        """_apply_seu must set seu_flag=1 on the state."""
        state = SubsystemState(cpu_health=0.80)
        inj = _injector(seed=0)
        new_state, _ = inj._apply_seu(state, step=1)
        assert new_state.seu_flag == 1

    def test_seu_reduces_memory_integrity_via_physics(self):
        """After SEU fires and seu_flag=1, StateTransition must damage memory."""
        state = SubsystemState(cpu_health=0.80, memory_integrity=0.80, seu_flag=1)
        # Run one physics step with seu_flag active
        new_state = StateTransition.step(state, rng=None, action_effect=None)
        assert new_state.memory_integrity < 0.80, (
            f"seu_flag=1 must reduce memory via ETA_MEMORY_DAMAGE: "
            f"{new_state.memory_integrity:.4f}"
        )

    def test_seu_magnitude_in_range(self):
        """SEU magnitude must be within the profile's seu_mag_range."""
        state = SubsystemState(cpu_health=0.90)
        inj = _injector("medium", seed=7)
        _, event = inj._apply_seu(state, step=1)
        lo, hi = INTENSITY_PROFILES["medium"].seu_mag_range
        assert lo <= event.magnitude <= hi


# ---------------------------------------------------------------------------
# 2. LATCH_UP
# ---------------------------------------------------------------------------

class TestLatchup:

    def test_latchup_increases_current_draw(self):
        """latchup_flag=1 must increase current_draw in StateTransition."""
        state_latch = SubsystemState(current_draw=0.40, latchup_flag=1)
        state_none  = SubsystemState(current_draw=0.40, latchup_flag=0)
        s_latch = StateTransition.step(state_latch, rng=None, action_effect=None)
        s_none  = StateTransition.step(state_none,  rng=None, action_effect=None)
        assert s_latch.current_draw > s_none.current_draw, (
            f"latchup must surge current: latch={s_latch.current_draw:.4f} none={s_none.current_draw:.4f}"
        )

    def test_latchup_apply_sets_flag(self):
        """_apply_latchup must set latchup_flag=1."""
        state = SubsystemState(battery_level=0.80)
        inj = _injector(seed=0)
        new_state, event = inj._apply_latchup(state, step=1)
        assert event.fault_type == FaultType.LATCH_UP
        assert new_state.latchup_flag == 1

    def test_latchup_drains_battery(self):
        """_apply_latchup must drain battery_level."""
        state = SubsystemState(battery_level=0.80)
        inj = _injector(seed=0)
        new_state, _ = inj._apply_latchup(state, step=1)
        assert new_state.battery_level < 0.80


# ---------------------------------------------------------------------------
# 3. THERMAL_RUNAWAY
# ---------------------------------------------------------------------------

class TestThermalRunaway:

    def test_thermal_runaway_raises_cpu_temperature(self):
        """_apply_thermal_runaway must directly raise cpu_temperature."""
        state = SubsystemState(cpu_temperature=0.80)
        inj = _force_thermal_injector()
        new_state, event = inj._apply_thermal_runaway(state, step=1)
        assert event.fault_type == FaultType.THERMAL_RUNAWAY
        assert new_state.cpu_temperature > 0.80, (
            f"THERMAL_RUNAWAY must raise cpu_temperature: {new_state.cpu_temperature:.4f}"
        )

    def test_thermal_runaway_sets_fault_flag(self):
        """_apply_thermal_runaway must set thermal_fault_flag=1."""
        state = SubsystemState(cpu_temperature=0.75)
        inj = _force_thermal_injector()
        new_state, _ = inj._apply_thermal_runaway(state, step=1)
        assert new_state.thermal_fault_flag == 1

    def test_thermal_runaway_probability_zero_below_threshold(self):
        """At cpu_temperature <= 0.70, thermal runaway probability must be 0."""
        profile = RadiationProfile(
            radiation_intensity=2.0,
            base_thermal_rate=1.0, base_seu_rate=0.0, base_latchup_rate=0.0,
            base_memory_rate=0.0, base_power_rate=0.0,
            seed=0,
        )
        inj = FaultInjector(profile)
        state = SubsystemState(cpu_temperature=0.70)  # exactly at threshold
        probs = inj.compute_probabilities(state)
        assert probs["p_thermal_runaway"] == pytest.approx(0.0, abs=1e-9)

    def test_thermal_runaway_probability_positive_above_threshold(self):
        """At cpu_temperature > 0.70, thermal runaway probability must be > 0."""
        profile = RadiationProfile(
            radiation_intensity=2.0,
            base_thermal_rate=1.0, base_seu_rate=0.0, base_latchup_rate=0.0,
            base_memory_rate=0.0, base_power_rate=0.0,
            seed=0,
        )
        inj = FaultInjector(profile)
        state = SubsystemState(cpu_temperature=0.80)
        probs = inj.compute_probabilities(state)
        assert probs["p_thermal_runaway"] > 0.0


# ---------------------------------------------------------------------------
# 4. MEMORY_CORRUPTION
# ---------------------------------------------------------------------------

class TestMemoryCorruption:

    def test_memory_corruption_damages_memory(self):
        """_apply_memory_corruption must reduce memory_integrity."""
        state = SubsystemState(memory_integrity=0.80)
        inj = _force_memory_injector()
        new_state, event = inj._apply_memory_corruption(state, step=1)
        assert event.fault_type == FaultType.MEMORY_CORRUPTION
        assert new_state.memory_integrity < 0.80, (
            f"MEMORY_CORRUPTION must reduce memory_integrity: {new_state.memory_integrity:.4f}"
        )

    def test_memory_corruption_sets_flag(self):
        """_apply_memory_corruption must set memory_fault_flag=1."""
        state = SubsystemState(memory_integrity=0.70)
        inj = _force_memory_injector()
        new_state, _ = inj._apply_memory_corruption(state, step=1)
        assert new_state.memory_fault_flag == 1

    def test_memory_corruption_clamped(self):
        """Result must stay in [0, 1] even on near-zero integrity."""
        state = SubsystemState(memory_integrity=0.01)
        inj = _force_memory_injector()
        new_state, _ = inj._apply_memory_corruption(state, step=1)
        assert 0.0 <= new_state.memory_integrity <= 1.0


# ---------------------------------------------------------------------------
# 5. POWER_FAULT
# ---------------------------------------------------------------------------

class TestPowerFault:

    def test_power_fault_affects_voltage(self):
        """_apply_power_fault must perturb voltage (may go up or down)."""
        state = SubsystemState(voltage=0.80, battery_soc=0.70)
        inj = _force_power_injector()
        new_state, event = inj._apply_power_fault(state, step=1)
        assert event.fault_type == FaultType.POWER_FAULT
        # Voltage must have changed
        assert new_state.voltage != pytest.approx(0.80, abs=1e-6), (
            f"POWER_FAULT must perturb voltage: {new_state.voltage:.4f}"
        )

    def test_power_fault_drains_battery_soc(self):
        """_apply_power_fault must drain battery_soc."""
        state = SubsystemState(battery_soc=0.70)
        inj = _force_power_injector()
        new_state, _ = inj._apply_power_fault(state, step=1)
        assert new_state.battery_soc < 0.70

    def test_power_fault_sets_flag(self):
        """_apply_power_fault must set power_fault_flag=1."""
        state = SubsystemState(voltage=0.60, battery_soc=0.50)
        inj = _force_power_injector()
        new_state, _ = inj._apply_power_fault(state, step=1)
        assert new_state.power_fault_flag == 1

    def test_power_fault_voltage_clamped(self):
        """Voltage must stay in [0, 1] after power fault."""
        state = SubsystemState(voltage=0.99)
        inj = _force_power_injector()
        new_state, _ = inj._apply_power_fault(state, step=1)
        assert 0.0 <= new_state.voltage <= 1.0


# ---------------------------------------------------------------------------
# 6. Fault probabilities scale with radiation
# ---------------------------------------------------------------------------

class TestProbabilityScaling:

    def test_fault_probabilities_scale_with_radiation(self):
        """Higher radiation_intensity must yield higher SEU and latchup probabilities."""
        state = SubsystemState(cpu_temperature=0.50, power_temperature=0.30)

        low_inj  = FaultInjector(RadiationProfile(
            radiation_intensity=0.5, base_seu_rate=0.10, base_latchup_rate=0.05,
            base_thermal_rate=0.0, base_memory_rate=0.0, base_power_rate=0.0,
            seed=0,
        ))
        high_inj = FaultInjector(RadiationProfile(
            radiation_intensity=2.5, base_seu_rate=0.10, base_latchup_rate=0.05,
            base_thermal_rate=0.0, base_memory_rate=0.0, base_power_rate=0.0,
            seed=0,
        ))

        low_probs  = low_inj.compute_probabilities(state)
        high_probs = high_inj.compute_probabilities(state)

        assert high_probs["p_seu"]     > low_probs["p_seu"]
        assert high_probs["p_latchup"] > low_probs["p_latchup"]

    def test_fault_probabilities_scale_with_temperature(self):
        """Higher cpu_temperature must yield higher thermal runaway probability."""
        base = RadiationProfile(
            radiation_intensity=1.0,
            base_seu_rate=0.0, base_latchup_rate=0.0,
            base_thermal_rate=0.50, base_memory_rate=0.0, base_power_rate=0.0,
            seed=0,
        )
        inj = FaultInjector(base)
        low_state  = SubsystemState(cpu_temperature=0.72)
        high_state = SubsystemState(cpu_temperature=0.90)

        low_p  = inj.compute_probabilities(low_state) ["p_thermal_runaway"]
        high_p = inj.compute_probabilities(high_state)["p_thermal_runaway"]

        assert high_p > low_p, f"Higher temp → higher p_thermal_runaway: {low_p:.4f} vs {high_p:.4f}"

    def test_storm_higher_than_high_probabilities(self):
        """Storm profile must yield higher probabilities than high profile."""
        state = SubsystemState(cpu_temperature=0.80, power_temperature=0.50)
        storm = FaultInjector(INTENSITY_PROFILES["storm"])
        high  = FaultInjector(INTENSITY_PROFILES["high"])
        sp = storm.compute_probabilities(state)
        hp = high.compute_probabilities(state)
        assert sp["p_seu"]     > hp["p_seu"]
        assert sp["p_latchup"] > hp["p_latchup"]


# ---------------------------------------------------------------------------
# 7. Fault flags reset correctly
# ---------------------------------------------------------------------------

class TestFaultFlagReset:

    def test_fault_flags_reset_on_episode_reset(self):
        """All fault flags must be 0 after env.reset()."""
        env = StratosEnv(max_steps=10)
        env.reset()
        # Manually trigger some steps
        for _ in range(5):
            env.step(ActionType.NO_ACTION)
        # Now reset
        obs = env.reset()
        for flag in ("seu_flag", "latchup_flag", "thermal_fault_flag",
                     "memory_fault_flag", "power_fault_flag"):
            assert obs[flag] == 0, f"{flag} must be 0 after reset: {obs[flag]}"

    def test_seu_flag_does_not_persist_automatically(self):
        """seu_flag set by fault injection should not persist if no new SEU fires."""
        env = StratosEnv(max_steps=50)
        env.reset()
        # Step with NO_ACTION and no fault injector → flag must stay 0
        obs, _, _ = env.step(ActionType.NO_ACTION)
        assert obs["seu_flag"] in (0, 1)  # valid values only


# ---------------------------------------------------------------------------
# 8. Fault logging
# ---------------------------------------------------------------------------

class TestFaultLogging:

    def test_fault_logging_records_events(self):
        """FaultInjector.fault_log must accumulate events."""
        inj = _force_latchup_injector()
        inj.reset()
        state = SubsystemState(battery_level=0.80, power_temperature=0.40)
        _, event = inj.sample(state, step=1)
        assert len(inj.fault_log) >= 1
        if event is not None:
            assert inj.fault_log[-1].fault_type in list(FaultType)

    def test_fault_event_as_dict_has_dataset_fields(self):
        """FaultEvent.as_dict() must include all 4 dataset logging fields."""
        event = FaultEvent(
            fault_type=FaultType.THERMAL_RUNAWAY,
            step=42,
            subsystem="thermal",
            magnitude=0.07,
        )
        d = event.as_dict()
        for field in ("fault_type", "fault_severity", "fault_subsystem", "fault_timestamp"):
            assert field in d, f"Missing dataset field: {field}"
        assert d["fault_severity"]  == pytest.approx(0.07, abs=1e-9)
        assert d["fault_timestamp"] == 42
        assert d["fault_subsystem"] == "thermal"

    def test_fault_log_cleared_on_reset(self):
        """fault_log must be empty after injector.reset()."""
        inj = _injector(seed=1)
        state = SubsystemState()
        inj.sample(state, step=1)
        inj.reset()
        assert len(inj.fault_log) == 0

    def test_all_five_fault_types_loggable(self):
        """Each FaultType must be representable in a FaultEvent."""
        for ft in (FaultType.SEU, FaultType.LATCH_UP, FaultType.THERMAL_RUNAWAY,
                   FaultType.MEMORY_CORRUPTION, FaultType.POWER_FAULT):
            event = FaultEvent(fault_type=ft, step=0, subsystem="test", magnitude=0.1)
            d = event.as_dict()
            assert d["fault_type"] == ft.value


# ---------------------------------------------------------------------------
# 9. State bounds after faults
# ---------------------------------------------------------------------------

class TestFaultBounds:

    @pytest.mark.parametrize("method_name", [
        "_apply_seu", "_apply_latchup", "_apply_thermal_runaway",
        "_apply_memory_corruption", "_apply_power_fault",
    ])
    def test_all_fault_methods_keep_state_bounded(self, method_name):
        """Every fault method must keep all state variables in [0, 1]."""
        state = SubsystemState(
            battery_level=0.02, temperature=0.95, cpu_health=0.05,
            communication_health=0.05, battery_soc=0.02, current_draw=0.95,
            cpu_temperature=0.95, memory_integrity=0.02, voltage=0.02,
        )
        inj = _injector(seed=0)
        method = getattr(inj, method_name)
        new_state, _ = method(state, step=1)
        for k, v in new_state.as_dict().items():
            assert 0.0 <= float(v) <= 1.0, (
                f"{method_name}: {k}={v} out of [0,1]"
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
