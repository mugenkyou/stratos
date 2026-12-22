"""
STRATOS — Phase 2: Physics Model Tests
tests/test_phase6_physics.py

Validates the five physically-motivated subsystem update functions:
  1. Thermal model  — cpu_temperature rises with cpu_load
  2. Power model    — latchup_flag surges current_draw
  3. Battery model  — battery_soc drains with high current_draw
  4. Memory model   — SEU flag degrades memory_integrity; RESET_CPU repairs it
  5. CPU load model — REDUCE_LOAD action sheds cpu_load
  6. Bounds safety  — all variables stay in [0, 1] across full rollouts
  7. Determinism    — seed=None envs are identical
  8. Reproducibility — same seed produces same trajectory
  9. Long-run stability — 5000 steps, all values finite and in [0, 1]
"""

import pytest
import numpy as np

from stratos.environment.state_model import (
    SubsystemState,
    StateBounds,
    StateTransition,
    update_cpu_temperature,
    update_current_draw,
    update_battery_soc,
    update_memory_integrity,
    update_cpu_load,
    ALPHA_HEAT_GEN,
    ETA_MEMORY_DAMAGE,
    MU_MEMORY_REPAIR,
    GAMMA_LATCHUP,
    SOLAR_CHARGE,
    COOLING_HEADROOM,
    clamp,
)
from stratos.environment import StratosEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
from stratos.environment.actions import ActionType, ActionProcessor, ActionEffect


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _nominal() -> SubsystemState:
    """Return a healthy nominal state."""
    return SubsystemState()


def _apply_action(action: ActionType, state: SubsystemState) -> ActionEffect:
    """Apply action to state and return the effect object."""
    _, effect = ActionProcessor.apply(action, state, step=1)
    return effect


def _make_seeded_env(seed: int = 42) -> StratosEnv:
    p = INTENSITY_PROFILES["medium"]
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosEnv(fault_injector=FaultInjector(profile), max_steps=5001, seed=seed)


# ---------------------------------------------------------------------------
# 1. Thermal Model
# ---------------------------------------------------------------------------

class TestThermalModel:

    def test_high_load_raises_temperature(self):
        """Higher cpu_load must produce a larger temperature increase."""
        state_low  = SubsystemState(cpu_load=0.10, cpu_temperature=0.30)
        state_high = SubsystemState(cpu_load=0.90, cpu_temperature=0.30)
        t_low  = update_cpu_temperature(state_low,  rng=None)
        t_high = update_cpu_temperature(state_high, rng=None)
        assert t_high > t_low, (
            f"Higher cpu_load should produce higher temperature: "
            f"t_high={t_high:.4f}, t_low={t_low:.4f}"
        )

    def test_temperature_rises_monotonically_with_load(self):
        """Temperature increase should correlate positively with cpu_load."""
        base_temp = 0.30
        prev_t = None
        for load in [0.1, 0.3, 0.5, 0.7, 0.9]:
            state = SubsystemState(cpu_load=load, cpu_temperature=base_temp)
            t = update_cpu_temperature(state, rng=None)
            if prev_t is not None:
                assert t > prev_t, f"Temperature should increase as load increases: load={load}"
            prev_t = t

    def test_hot_cpu_stays_hot_without_cooling(self):
        """Near-maximum temperature with full load should not cool down quickly."""
        state = SubsystemState(cpu_load=0.90, cpu_temperature=0.85)
        t_next = update_cpu_temperature(state, rng=None)
        assert t_next >= 0.75, f"Hot CPU should not cool rapidly: t_next={t_next:.4f}"

    def test_cooling_headroom_constant_used(self):
        """COOLING_HEADROOM must be positive and < 1."""
        assert 0.0 < COOLING_HEADROOM < 1.0

    def test_rng_adds_noise(self):
        """With an explicit RNG, results should differ across multiple calls."""
        rng = np.random.default_rng(0)
        state = SubsystemState(cpu_load=0.50, cpu_temperature=0.40)
        results = {update_cpu_temperature(state, rng=rng) for _ in range(10)}
        assert len(results) > 1, "RNG should introduce variation in cpu_temperature"

    def test_no_rng_is_deterministic(self):
        """rng=None must always produce the same result."""
        state = SubsystemState(cpu_load=0.60, cpu_temperature=0.35)
        results = [update_cpu_temperature(state, rng=None) for _ in range(5)]
        assert len(set(results)) == 1, "rng=None must be deterministic"

    def test_output_clamped(self):
        """Output must always be in [0, 1] even at extremes."""
        # Max possible heat: full load, zero temperature
        state = SubsystemState(cpu_load=1.0, cpu_temperature=0.0)
        for _ in range(100):
            t = update_cpu_temperature(state, rng=None)
            assert 0.0 <= t <= 1.0


# ---------------------------------------------------------------------------
# 2. Power Model
# ---------------------------------------------------------------------------

class TestPowerModel:

    def test_latchup_surges_current(self):
        """latchup_flag=1 must increase current_draw."""
        state_no_latch = SubsystemState(current_draw=0.40, latchup_flag=0)
        state_latchup  = SubsystemState(current_draw=0.40, latchup_flag=1)
        i_normal  = update_current_draw(state_no_latch)
        i_latchup = update_current_draw(state_latchup)
        assert i_latchup > i_normal, (
            f"Latch-up must surge current: normal={i_normal:.4f}, latchup={i_latchup:.4f}"
        )

    def test_latchup_surge_magnitude(self):
        """Surge should be ~(1 + γ) * current_draw."""
        state = SubsystemState(current_draw=0.50, latchup_flag=1)
        i_next = update_current_draw(state)
        expected = clamp(state.current_draw * (1.0 + GAMMA_LATCHUP))
        assert i_next == pytest.approx(expected, abs=1e-6)

    def test_natural_decay_without_latchup(self):
        """Without latch-up, current should decrease toward a lower baseline."""
        state = SubsystemState(current_draw=0.80, latchup_flag=0)
        i_next = update_current_draw(state)
        assert i_next < 0.80, f"Current should decay without latch-up: {i_next:.4f}"

    def test_load_shedding_reduces_current(self):
        """load_shedding > 0 must reduce current_draw further."""
        state = SubsystemState(current_draw=0.60, latchup_flag=0)
        i_no_shed = update_current_draw(state, load_shedding=0.0)
        i_shed    = update_current_draw(state, load_shedding=0.25)
        assert i_shed < i_no_shed, "Load shedding should further reduce current"

    def test_output_clamped(self):
        """Output must always be in [0, 1]."""
        state = SubsystemState(current_draw=0.99, latchup_flag=1)
        i_next = update_current_draw(state)
        assert 0.0 <= i_next <= 1.0


# ---------------------------------------------------------------------------
# 3. Battery Model
# ---------------------------------------------------------------------------

class TestBatteryModel:

    def test_high_current_drains_battery_faster(self):
        """Higher current_draw must cause larger battery_soc drop per step."""
        state_low  = SubsystemState(battery_soc=0.90, current_draw=0.20, voltage=0.85)
        state_high = SubsystemState(battery_soc=0.90, current_draw=0.80, voltage=0.85)
        soc_low  = update_battery_soc(state_low)
        soc_high = update_battery_soc(state_high)
        assert soc_high < soc_low, (
            f"Higher current should drain battery faster: "
            f"soc_high={soc_high:.4f}, soc_low={soc_low:.4f}"
        )

    def test_solar_charge_is_added(self):
        """Solar charge must be subtracted from energy_consumption, not added to drain."""
        state = SubsystemState(battery_soc=0.90, current_draw=0.01, voltage=0.85)
        soc_next = update_battery_soc(state)
        energy = state.current_draw * state.voltage
        expected = clamp(state.battery_soc - energy + SOLAR_CHARGE)
        assert soc_next == pytest.approx(expected, abs=1e-6)

    def test_battery_decreases_over_time(self):
        """At nominal conditions, battery_soc should decrease over many steps."""
        state = SubsystemState(battery_soc=0.90, current_draw=0.40, voltage=0.85)
        for _ in range(20):
            new_soc = update_battery_soc(state)
            state = SubsystemState(**{**state.as_dict(), "battery_soc": new_soc})
        assert state.battery_soc < 0.90, "Battery SOC should drain over time"

    def test_output_clamped(self):
        """Output must always be in [0, 1]."""
        state = SubsystemState(battery_soc=0.001, current_draw=1.0, voltage=1.0)
        soc = update_battery_soc(state)
        assert 0.0 <= soc <= 1.0


# ---------------------------------------------------------------------------
# 4. Memory Model
# ---------------------------------------------------------------------------

class TestMemoryModel:

    def test_seu_degrades_memory(self):
        """seu_flag=1 must reduce memory_integrity by ETA_MEMORY_DAMAGE."""
        state = SubsystemState(memory_integrity=1.0, seu_flag=1)
        m_next = update_memory_integrity(state, memory_scrub=False)
        expected = clamp(1.0 - ETA_MEMORY_DAMAGE)
        assert m_next == pytest.approx(expected, abs=1e-6)

    def test_no_seu_no_change(self):
        """Without SEU and no scrub, memory_integrity is unchanged."""
        state = SubsystemState(memory_integrity=0.85, seu_flag=0)
        m_next = update_memory_integrity(state, memory_scrub=False)
        assert m_next == pytest.approx(0.85, abs=1e-6)

    def test_memory_scrub_repairs(self):
        """memory_scrub=True must increase memory_integrity by MU_MEMORY_REPAIR."""
        state = SubsystemState(memory_integrity=0.60, seu_flag=0)
        m_next = update_memory_integrity(state, memory_scrub=True)
        expected = clamp(0.60 + MU_MEMORY_REPAIR)
        assert m_next == pytest.approx(expected, abs=1e-6)

    def test_seu_and_scrub_combined(self):
        """SEU damage and scrub cancel partially."""
        state = SubsystemState(memory_integrity=0.80, seu_flag=1)
        m_next = update_memory_integrity(state, memory_scrub=True)
        expected = clamp(0.80 - ETA_MEMORY_DAMAGE + MU_MEMORY_REPAIR)
        assert m_next == pytest.approx(expected, abs=1e-6)

    def test_no_scrub_no_repair(self):
        """memory_scrub=False must not repair memory."""
        state = SubsystemState(memory_integrity=0.70, seu_flag=0)
        m_next = update_memory_integrity(state, memory_scrub=False)
        assert m_next == pytest.approx(0.70, abs=1e-6)

    def test_output_clamped(self):
        """Output must always be in [0, 1]."""
        state = SubsystemState(memory_integrity=0.95, seu_flag=0)
        m_next = update_memory_integrity(state, memory_scrub=True)  # would overshoot 1.0
        assert 0.0 <= m_next <= 1.0


# ---------------------------------------------------------------------------
# 5. CPU Load Dynamics
# ---------------------------------------------------------------------------

class TestCpuLoadDynamics:

    def test_reduce_load_lowers_cpu_load(self):
        """load_shedding > 0 must decrease cpu_load."""
        state = SubsystemState(cpu_load=0.70)
        load_nothing = update_cpu_load(state, load_shedding=0.0, rng=None)
        load_shed    = update_cpu_load(state, load_shedding=0.25, rng=None)
        assert load_shed < load_nothing, (
            f"Load shedding must lower cpu_load: shed={load_shed:.4f}, nothing={load_nothing:.4f}"
        )

    def test_mean_reversion_toward_nominal(self):
        """Without load shedding, high cpu_load drifts down toward 0.30."""
        state = SubsystemState(cpu_load=0.80)
        load_next = update_cpu_load(state, load_shedding=0.0, rng=None)
        assert load_next < 0.80, "High cpu_load should mean-revert downward"

    def test_low_load_mean_reverts_upward(self):
        """Low cpu_load should drift up toward nominal (0.30)."""
        state = SubsystemState(cpu_load=0.05)
        load_next = update_cpu_load(state, load_shedding=0.0, rng=None)
        assert load_next > 0.05, "Low cpu_load should mean-revert upward"

    def test_rng_noise_adds_variation(self):
        """With explicit RNG, cpu_load should vary across calls."""
        rng = np.random.default_rng(7)
        state = SubsystemState(cpu_load=0.30)
        results = {update_cpu_load(state, load_shedding=0.0, rng=rng) for _ in range(10)}
        assert len(results) > 1, "RNG should introduce variation in cpu_load"

    def test_output_clamped(self):
        """Output must always be in [0, 1]."""
        state = SubsystemState(cpu_load=0.01)
        load = update_cpu_load(state, load_shedding=0.5, rng=None)
        assert 0.0 <= load <= 1.0


# ---------------------------------------------------------------------------
# 6. Bounds safety — full rollout
# ---------------------------------------------------------------------------

class TestBoundsSafety:

    def test_all_vars_in_range_deterministic(self):
        """200-step no-seed rollout: all obs variables must stay in [0, 1]."""
        env = StratosEnv(max_steps=200)
        env.reset()
        for _ in range(200):
            obs, done, _ = env.step(ActionType.DO_NOTHING)
            for k, v in obs.items():
                if k.endswith("_severity") or k == "severity_level_total":
                    assert v in range(16)    # integer levels: 0-3 per fault, not a fraction
                elif isinstance(v, (int, float)):
                    assert 0.0 <= v <= 1.0, f"[no-seed] {k}={v} out of [0,1]"
            if done:
                break

    def test_all_vars_in_range_seeded_with_faults(self):
        """300-step seeded env with faults: all obs variables must stay in [0, 1]."""
        env = _make_seeded_env(seed=99)
        env.reset()
        for _ in range(300):
            obs, done, _ = env.step(0)
            for k, v in obs.items():
                if k.endswith("_severity") or k == "severity_level_total":
                    assert v in range(16)    # integer levels: 0-3 per fault, not a fraction
                elif isinstance(v, (int, float)):
                    assert 0.0 <= v <= 1.0, f"[seeded] {k}={v} out of [0,1]"
            if done:
                break

    def test_all_action_types_keep_vars_in_range(self):
        """Each action type must not push any variable outside [0, 1]."""
        for action in ActionType:
            state = SubsystemState(
                battery_level=0.80, temperature=0.50, cpu_health=0.70,
                communication_health=0.80, cpu_load=0.50, memory_integrity=0.80,
            )
            effect = _apply_action(action, state)
            next_state = StateTransition.step(state, rng=None, action_effect=effect)
            for k, v in next_state.as_dict().items():
                assert 0.0 <= v <= 1.0, f"Action {action.name}: {k}={v} out of [0,1]"


# ---------------------------------------------------------------------------
# 7. Determinism (no-seed = no noise)
# ---------------------------------------------------------------------------

class TestDeterminism:

    def test_no_seed_envs_identical(self):
        """Two no-seed envs must produce identical trajectories."""
        env_a = StratosEnv(max_steps=100)
        env_b = StratosEnv(max_steps=100)
        h_a = env_a.run(max_steps=100)
        h_b = env_b.run(max_steps=100)
        assert len(h_a) == len(h_b)
        for ra, rb in zip(h_a, h_b):
            for key in ("voltage", "cpu_temperature", "battery_soc", "memory_integrity"):
                assert ra[key] == pytest.approx(rb[key], abs=1e-12), (
                    f"Divergence at key={key}: {ra[key]} vs {rb[key]}"
                )

    def test_step_deterministic_no_rng(self):
        """StateTransition.step with rng=None must always return identical results."""
        state = SubsystemState()
        results = [StateTransition.step(state, rng=None).as_dict() for _ in range(5)]
        for key in results[0]:
            values = [r[key] for r in results]
            assert len(set(values)) == 1, f"Non-deterministic key={key}: {values}"


# ---------------------------------------------------------------------------
# 8. Reproducibility (same seed = same trajectory)
# ---------------------------------------------------------------------------

class TestReproducibility:

    def test_same_seed_identical_trajectories(self):
        """Two envs with identical seed must produce identical obs trajectories."""
        env_a = _make_seeded_env(seed=5)
        env_b = _make_seeded_env(seed=5)
        env_a.reset(); env_b.reset()
        for _ in range(50):
            obs_a, done_a, _ = env_a.step(0)
            obs_b, done_b, _ = env_b.step(0)
            for key in ("voltage", "cpu_temperature", "memory_integrity", "cpu_load"):
                assert obs_a[key] == pytest.approx(obs_b[key], abs=1e-10), (
                    f"Seed mismatch at key={key}"
                )
            if done_a or done_b:
                break

    def test_different_seeds_diverge(self):
        """Different seeds must produce divergent trajectories."""
        env_a = _make_seeded_env(seed=1)
        env_b = _make_seeded_env(seed=2)
        env_a.reset(); env_b.reset()
        diffs = []
        for _ in range(30):
            obs_a, da, _ = env_a.step(0)
            obs_b, db, _ = env_b.step(0)
            diff = abs(obs_a.get("cpu_temperature", 0) - obs_b.get("cpu_temperature", 0))
            diffs.append(diff)
            if da or db:
                break
        assert max(diffs) > 1e-6, "Different seeds should diverge"


# ---------------------------------------------------------------------------
# 9. Long-run stability (5000 steps)
# ---------------------------------------------------------------------------

class TestLongRunStability:

    def test_physics_stability_long_run(self):
        """
        5000-step no-action rollout must:
          - Not crash or raise an exception
          - Keep all state values finite (no NaN or Inf)
          - Keep all state values in [0, 1]
        """
        env = StratosEnv(max_steps=5000)
        env.reset()

        for step in range(5000):
            obs, done, _ = env.step(ActionType.DO_NOTHING)

            # Check every observable field
            for k, v in obs.items():
                if k.endswith("_severity") or k == "severity_level_total":
                    assert v in range(16)    # integer levels: 0-3 per fault, not a fraction
                elif isinstance(v, (int, float)):
                    assert np.isfinite(v), f"Step {step}: {k}={v} is non-finite"
                    assert 0.0 <= v <= 1.0, f"Step {step}: {k}={v} out of [0,1]"

            if done:
                # Episode ended early (some failure condition) — that's fine,
                # assert it ended cleanly and break
                assert isinstance(done, bool)
                break

    def test_physics_stability_seeded_long_run(self):
        """
        5000-step seeded rollout with medium radiation must stay bounded.
        Uses DO_NOTHING to be deterministic.
        """
        env = _make_seeded_env(seed=13)
        env.reset()

        for step in range(5000):
            obs, done, _ = env.step(ActionType.DO_NOTHING)
            for k, v in obs.items():
                if k.endswith("_severity") or k == "severity_level_total":
                    assert v in range(16)    # integer levels: 0-3 per fault, not a fraction
                elif isinstance(v, (int, float)):
                    assert np.isfinite(v), f"Step {step}: {k}={v} non-finite"
                    assert 0.0 <= v <= 1.0, f"Step {step}: {k}={v} out of [0,1]"
            if done:
                break

    def test_all_physics_keys_finite_after_5000_steps(self):
        """
        Walk through the full state dict (not just obs) and verify every
        field remains finite over a 5000-step deterministic run.
        """
        env = StratosEnv(max_steps=5000)
        env.reset()
        for _ in range(5000):
            _, done, _ = env.step(ActionType.DO_NOTHING)
            state_dict = env.state.as_dict()
            for k, v in state_dict.items():
                assert np.isfinite(float(v)), f"State field {k}={v} non-finite"
                assert 0.0 <= float(v) <= 1.0, f"State field {k}={v} out of [0,1]"
            if done:
                break


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
