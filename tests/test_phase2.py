"""
STRATOS — Phase 2: Radiation Fault Injection Layer
tests/test_phase2.py

Validates:
  1. Reproducibility — same seed → identical trajectory
  2. Fault logging   — events appear in history with correct fields
  3. SEU effect      — cpu_health visibly drops after SEU
  4. Latch-up effect — temperature spikes after latch-up
  5. Telemetry corruption — observed ≠ true state; true state unchanged
  6. Intensity profiles  — high intensity terminates before low
  7. Phase 1 compatibility — all Phase 1 behaviour preserved when injector=None
"""

import pytest

from stratos.environment import (
    StratosEnv,
    SubsystemState,
    StateBounds,
    FaultInjector,
    FaultType,
    RadiationProfile,
    INTENSITY_PROFILES,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _guaranteed_seu_injector(seed: int = 0) -> FaultInjector:
    """Injector that fires SEU every step (p=1), no latch-up, no telemetry."""
    return FaultInjector(RadiationProfile(
        p_seu=1.0,        p_latchup=0.0,     p_telemetry=0.0,
        seu_mag_range=(0.10, 0.10),   # deterministic magnitude
        # Zero all state-dependent base rates so only p_seu drives faults
        base_seu_rate=0.0, base_latchup_rate=0.0,
        base_thermal_rate=0.0, base_memory_rate=0.0, base_power_rate=0.0,
        seed=seed,
    ))


def _guaranteed_latchup_injector(seed: int = 0) -> FaultInjector:
    """Injector that fires latch-up every step (p=1), no SEU, no telemetry."""
    return FaultInjector(RadiationProfile(
        p_seu=0.0,        p_latchup=1.0,     p_telemetry=0.0,
        latchup_drain_range=(0.05, 0.05),
        latchup_heat_range=(0.10, 0.10),
        # Zero state-dependent base rates so only p_latchup drives faults
        base_seu_rate=0.0, base_latchup_rate=0.0,
        base_thermal_rate=0.0, base_memory_rate=0.0, base_power_rate=0.0,
        seed=seed,
    ))


def _guaranteed_telemetry_injector(seed: int = 0) -> FaultInjector:
    """Injector that fires telemetry corruption every step, no state faults."""
    return FaultInjector(RadiationProfile(
        p_seu=0.0,
        p_latchup=0.0,
        p_telemetry=1.0,
        telemetry_noise_max=0.05,
        seed=seed,
    ))


# ---------------------------------------------------------------------------
# 1. Reproducibility
# ---------------------------------------------------------------------------

class TestReproducibility:

    def test_same_seed_same_trajectory(self):
        """Two runs with the same seed must produce bit-for-bit identical history."""
        profile = RadiationProfile(p_seu=0.08, p_latchup=0.03, p_telemetry=0.10, seed=42)

        env_a = StratosEnv(fault_injector=FaultInjector(profile))
        env_b = StratosEnv(fault_injector=FaultInjector(profile))

        h_a = env_a.run(max_steps=200)
        h_b = env_b.run(max_steps=200)

        assert len(h_a) == len(h_b), "Episode lengths must match under same seed."
        for i, (ra, rb) in enumerate(zip(h_a, h_b)):
            for key in ("battery_level", "temperature", "cpu_health", "communication_health"):
                assert ra[key] == pytest.approx(rb[key], abs=1e-10), (
                    f"Mismatch at step {i}, key={key}: {ra[key]} vs {rb[key]}"
                )

    def test_different_seeds_different_trajectory(self):
        """Different seeds should produce statistically different trajectories."""
        profile_a = RadiationProfile(p_seu=0.15, p_latchup=0.05, seed=1)
        profile_b = RadiationProfile(p_seu=0.15, p_latchup=0.05, seed=999)

        env_a = StratosEnv(fault_injector=FaultInjector(profile_a))
        env_b = StratosEnv(fault_injector=FaultInjector(profile_b))

        h_a = env_a.run(max_steps=300)
        h_b = env_b.run(max_steps=300)

        # At least one step's cpu_health should differ (very high probability)
        diffs = [
            abs(h_a[i]["cpu_health"] - h_b[i]["cpu_health"])
            for i in range(min(len(h_a), len(h_b)))
        ]
        assert max(diffs) > 1e-6, (
            "Different seeds should produce at least some trajectory divergence."
        )

    def test_reset_restores_reproducibility(self):
        """Calling reset() and re-running must reproduce the same trajectory."""
        profile = RadiationProfile(p_seu=0.10, p_latchup=0.04, seed=7)
        env = StratosEnv(fault_injector=FaultInjector(profile))

        h1 = env.run(max_steps=150)
        h2 = env.run(max_steps=150)   # run() calls reset() internally

        assert len(h1) == len(h2)
        for ra, rb in zip(h1, h2):
            for key in ("battery_level", "temperature", "cpu_health", "communication_health"):
                assert ra[key] == pytest.approx(rb[key], abs=1e-10)


# ---------------------------------------------------------------------------
# 2. Fault logging
# ---------------------------------------------------------------------------

class TestFaultLogging:

    def test_seu_faults_appear_in_history(self):
        env = StratosEnv(fault_injector=_guaranteed_seu_injector())
        history = env.run(max_steps=50)

        fault_records = [r for r in history if r["fault_type"] == "SEU"]
        assert len(fault_records) > 0, "SEU faults must appear in history."

    def test_latchup_faults_appear_in_history(self):
        env = StratosEnv(fault_injector=_guaranteed_latchup_injector())
        history = env.run(max_steps=50)

        fault_records = [r for r in history if r["fault_type"] == "LATCH_UP"]
        assert len(fault_records) > 0

    def test_fault_record_fields_complete(self):
        env = StratosEnv(fault_injector=_guaranteed_seu_injector())
        history = env.run(max_steps=20)

        for record in history[1:]:   # skip step-0 (no fault possible at reset)
            assert "fault_type" in record
            assert "fault_subsystem" in record
            assert "fault_magnitude" in record

    def test_fault_log_property(self):
        env = StratosEnv(fault_injector=_guaranteed_seu_injector())
        env.run(max_steps=30)

        log = env.fault_log
        assert len(log) > 0
        for entry in log:
            assert "fault_type" in entry
            assert "step" in entry
            assert "subsystem" in entry
            assert "magnitude" in entry

    def test_no_faults_when_injector_is_none(self):
        env = StratosEnv()   # no injector
        history = env.run(max_steps=100)

        for record in history:
            assert record["fault_type"] is None
            assert record["fault_subsystem"] is None
            assert record["fault_magnitude"] is None


# ---------------------------------------------------------------------------
# 3. SEU effect
# ---------------------------------------------------------------------------

class TestSEUEffect:

    def test_seu_drops_cpu_health(self):
        """Guaranteed SEU every step must visibly degrade cpu_health."""
        env = StratosEnv(fault_injector=_guaranteed_seu_injector())
        history = env.run(max_steps=100)

        cpu_values = [r["cpu_health"] for r in history]
        # cpu_health must decline overall with p_seu=1 and mag=0.10/step
        assert cpu_values[0] > cpu_values[-1], (
            "cpu_health must degrade under guaranteed SEU fault injection."
        )

    def test_seu_causes_faster_failure_than_baseline(self):
        """Episode with SEU must end sooner than no-fault baseline."""
        baseline = StratosEnv()
        h_baseline = baseline.run(max_steps=2000)

        faulty = StratosEnv(fault_injector=_guaranteed_seu_injector())
        h_faulty = faulty.run(max_steps=2000)

        assert len(h_faulty) < len(h_baseline), (
            f"Faulty ({len(h_faulty)} steps) should terminate before "
            f"baseline ({len(h_baseline)} steps)."
        )

    def test_seu_subsystem_label(self):
        env = StratosEnv(fault_injector=_guaranteed_seu_injector())
        env.run(max_steps=20)

        for entry in env.fault_log:
            assert entry["fault_type"] == "SEU"
            assert entry["subsystem"] == "processing"


# ---------------------------------------------------------------------------
# 4. Latch-up effect
# ---------------------------------------------------------------------------

class TestLatchUpEffect:

    def test_latchup_spikes_temperature(self):
        """Guaranteed latch-up must push temperature higher than baseline."""
        # Run both for a short period and compare temperature peaks
        env_base = StratosEnv()
        h_base = env_base.run(max_steps=50)
        peak_base = max(r["temperature"] for r in h_base)

        env_faulty = StratosEnv(fault_injector=_guaranteed_latchup_injector())
        h_faulty = env_faulty.run(max_steps=50)
        peak_faulty = max(r["temperature"] for r in h_faulty)

        assert peak_faulty > peak_base, (
            f"Latch-up temp peak ({peak_faulty:.4f}) must exceed "
            f"baseline ({peak_base:.4f})."
        )

    def test_latchup_drains_battery_faster(self):
        env_base = StratosEnv()
        h_base = env_base.run(max_steps=100)

        env_faulty = StratosEnv(fault_injector=_guaranteed_latchup_injector())
        h_faulty = env_faulty.run(max_steps=100)

        # Battery at last shared step should be lower in faulty run
        last = min(len(h_base), len(h_faulty)) - 1
        assert h_faulty[last]["battery_level"] < h_base[last]["battery_level"], (
            "Battery should drain faster under guaranteed latch-up."
        )

    def test_latchup_causes_faster_failure(self):
        baseline = StratosEnv()
        h_b = baseline.run(max_steps=2000)

        faulty = StratosEnv(fault_injector=_guaranteed_latchup_injector())
        h_f = faulty.run(max_steps=2000)

        assert len(h_f) < len(h_b)


# ---------------------------------------------------------------------------
# 5. Telemetry corruption
# ---------------------------------------------------------------------------

class TestTelemetryCorruption:

    def test_observed_differs_from_true_state(self):
        """With p_telemetry=1, observations must deviate from true state."""
        env = StratosEnv(fault_injector=_guaranteed_telemetry_injector())
        obs = env.reset()
        obs_next, _, _ = env.step()

        true_state = env.state
        # At least one channel should differ between obs and true state
        channels = ["battery_level", "temperature", "cpu_health", "communication_health"]
        diffs = [
            abs(obs_next[ch] - getattr(true_state, ch))
            for ch in channels
        ]
        assert max(diffs) > 0, (
            "Telemetry corruption must produce observations ≠ true state."
        )

    def test_true_state_unchanged_by_telemetry(self):
        """True state (env.state) must be unaffected by telemetry corruption."""
        # Capture true state before and after a step with only telemetry corruption
        env = StratosEnv(fault_injector=_guaranteed_telemetry_injector())
        env.reset()

        # Step 1: record the deterministic next state without noise
        env_clean = StratosEnv()
        env_clean.reset()
        env_clean.step()
        clean_state = env_clean.state

        # Step 1 on noisy env
        env.step()
        noisy_true_state = env.state

        # True states must match (noise is obs-only)
        assert noisy_true_state.battery_level == pytest.approx(clean_state.battery_level, abs=1e-9)
        assert noisy_true_state.temperature   == pytest.approx(clean_state.temperature,   abs=1e-9)
        assert noisy_true_state.cpu_health    == pytest.approx(clean_state.cpu_health,     abs=1e-9)

    def test_telemetry_noise_bounded(self):
        """Observation values must remain in [0, 1] despite noise."""
        env = StratosEnv(fault_injector=_guaranteed_telemetry_injector())
        history = env.run(max_steps=200)

        for record in history:
            for key in ("battery_level", "temperature", "cpu_health", "communication_health"):
                assert 0.0 <= record[key] <= 1.0, (
                    f"Observation {key}={record[key]} out of bounds at step {record['step']}"
                )


# ---------------------------------------------------------------------------
# 6. Intensity profiles
# ---------------------------------------------------------------------------

class TestIntensityProfiles:

    def _run_with_profile(self, level: str, seed: int = 42) -> int:
        profile = RadiationProfile(
            **{k: v for k, v in INTENSITY_PROFILES[level].__dict__.items() if k != "seed"},
            seed=seed,
        )
        env = StratosEnv(fault_injector=FaultInjector(profile))
        history = env.run(max_steps=5000)
        return len(history) - 1   # number of steps taken

    def test_high_intensity_terminates_before_low(self):
        steps_low  = self._run_with_profile("low",  seed=0)
        steps_high = self._run_with_profile("high", seed=0)

        assert steps_high < steps_low, (
            f"High intensity ({steps_high} steps) must terminate before "
            f"low intensity ({steps_low} steps)."
        )

    def test_all_profiles_are_runnable(self):
        for level in ("low", "medium", "high"):
            profile = RadiationProfile(
                **{k: v for k, v in INTENSITY_PROFILES[level].__dict__.items() if k != "seed"},
                seed=1,
            )
            env = StratosEnv(fault_injector=FaultInjector(profile))
            history = env.run(max_steps=2000)
            assert len(history) >= 1, f"Profile '{level}' run returned empty history."

    def test_high_intensity_logs_more_faults(self):
        steps = 300

        def count_faults(level: str) -> int:
            profile = RadiationProfile(
                **{k: v for k, v in INTENSITY_PROFILES[level].__dict__.items() if k != "seed"},
                seed=77,
            )
            env = StratosEnv(fault_injector=FaultInjector(profile))
            env.run(max_steps=steps)
            return len(env.fault_log)

        assert count_faults("high") > count_faults("low"), (
            "High intensity profile must log more fault events than low."
        )


# ---------------------------------------------------------------------------
# 7. Phase 1 compatibility
# ---------------------------------------------------------------------------

class TestPhase1Compatibility:
    """Verify all Phase 1 behaviour is preserved when fault_injector=None."""

    def test_no_injector_is_deterministic(self):
        env_a = StratosEnv()
        env_b = StratosEnv()
        h_a = env_a.run(max_steps=300)
        h_b = env_b.run(max_steps=300)

        assert h_a == h_b, "Phase 1 mode must remain fully deterministic."

    def test_no_injector_fault_log_empty(self):
        env = StratosEnv()
        env.run(max_steps=100)
        assert env.fault_log == []

    def test_no_injector_history_has_null_fault_fields(self):
        env = StratosEnv()
        history = env.run(max_steps=50)
        for record in history:
            assert record["fault_type"] is None
            assert record["fault_subsystem"] is None
            assert record["fault_magnitude"] is None

    def test_failure_conditions_still_trigger(self):
        initial = SubsystemState(battery_level=0.11, temperature=0.85,
                                  cpu_health=0.5, communication_health=0.5)
        bounds = StateBounds(battery_critical=0.10, temperature_max=0.90,
                             cpu_min=0.15, comms_min=0.10)
        env = StratosEnv(initial_state=initial, bounds=bounds, max_steps=500)
        history = env.run(max_steps=500)

        assert history[-1]["done"] is True

    def test_reset_restores_state(self):
        env = StratosEnv()
        env.run(max_steps=100)
        obs = env.reset()

        assert obs["battery_level"] == pytest.approx(1.0)
        assert obs["temperature"]   == pytest.approx(0.2)
        assert obs["cpu_health"]    == pytest.approx(1.0)
        assert obs["communication_health"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
