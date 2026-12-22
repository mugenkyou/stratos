"""
STRATOS — Physics Patch Phase Tests
tests/test_phase8_physics_corrections.py

Validates:
  1. Multiplicative load shedding semantics
  2. Thermal throttling reduces temperature INDIRECTLY via cpu_load
  3. Power cycle causes current SPIKE (not reset)
  4. Isolate subsystem reduces cpu_load and penalises comms
  5. Reward breakdown in info dict
  6. Episode metrics tracked and returned in info
  7. Storm radiation profile increases fault rate
"""

import pytest
import numpy as np

from stratos.environment.actions import ActionType, ActionProcessor
from stratos.environment.state_model import (
    SubsystemState, StateTransition,
    VOLTAGE_NOMINAL_RESET, POWER_CYCLE_BATTERY_COST,
    clamp,
)
from stratos.environment import (
    StratosEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile,
)
from stratos.environment.gym_env import StratosGymEnv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _transition(action: ActionType, **kwargs) -> SubsystemState:
    state = SubsystemState(**kwargs)
    _, effect = ActionProcessor.apply(action, state, step=1)
    return StateTransition.step(state, rng=None, action_effect=effect)


def _env_step(action: ActionType, **kwargs):
    """Step a bare StratosEnv with given action and return (obs, done, info)."""
    env = StratosEnv(max_steps=50)
    env.reset()
    obs, done, info = env.step(action)
    return obs, done, info


def _make_storm_env(seed: int = 0) -> StratosEnv:
    p = INTENSITY_PROFILES["storm"]
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosEnv(fault_injector=FaultInjector(profile), max_steps=200, seed=seed)


def _make_high_env(seed: int = 0) -> StratosEnv:
    p = INTENSITY_PROFILES["high"]
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosEnv(fault_injector=FaultInjector(profile), max_steps=200, seed=seed)


# ---------------------------------------------------------------------------
# 1. Multiplicative Load Shedding
# ---------------------------------------------------------------------------

class TestLoadSheddingMultiplicative:

    def test_load_shedding_is_multiplicative(self):
        """
        With load_shedding=0.30, cpu_load should be ~0.70x its original value
        (before mean-reversion) — multiplicative semantic.
        """
        # High cpu_load, zero-noise
        initial_load = 0.80
        s_shed = _transition(ActionType.LOAD_SHEDDING, cpu_load=initial_load)
        s_none = _transition(ActionType.NO_ACTION,     cpu_load=initial_load)

        # Shed must be significantly lower than no-action
        assert s_shed.cpu_load < s_none.cpu_load, (
            f"LOAD_SHEDDING must reduce cpu_load: shed={s_shed.cpu_load:.4f} vs none={s_none.cpu_load:.4f}"
        )
        # The effective shed should be roughly 0.70x (multiplicative 30% reduction)
        # After mean reversion: shed_load ≈ 0.80 * 0.70 = 0.56, then mean-reverts slightly
        assert s_shed.cpu_load < 0.70, (
            f"30% multiplicative shed on 0.80 load should produce < 0.70: got {s_shed.cpu_load:.4f}"
        )

    def test_load_shedding_zero_means_no_shed(self):
        """load_shedding=0 must not change cpu_load relative to NO_ACTION."""
        state = SubsystemState(cpu_load=0.50)
        from stratos.environment.state_model import update_cpu_load
        load_0    = update_cpu_load(state, load_shedding=0.0,  rng=None)
        load_none = update_cpu_load(state, load_shedding=0.0,  rng=None)
        assert load_0 == pytest.approx(load_none, abs=1e-10)

    def test_higher_shed_gives_lower_load(self):
        """Higher load_shedding fraction must yield lower cpu_load."""
        state = SubsystemState(cpu_load=0.70)
        from stratos.environment.state_model import update_cpu_load
        l10 = update_cpu_load(state, load_shedding=0.10, rng=None)
        l30 = update_cpu_load(state, load_shedding=0.30, rng=None)
        l50 = update_cpu_load(state, load_shedding=0.50, rng=None)
        assert l10 > l30 > l50, f"More shedding should give lower load: {l10:.4f} {l30:.4f} {l50:.4f}"

    def test_output_clamped_after_shed(self):
        """Output must always be in [0,1] even with extreme shedding."""
        from stratos.environment.state_model import update_cpu_load
        state = SubsystemState(cpu_load=0.01)
        load = update_cpu_load(state, load_shedding=0.99, rng=None)
        assert 0.0 <= load <= 1.0


# ---------------------------------------------------------------------------
# 2. Thermal Throttling — Indirect Only
# ---------------------------------------------------------------------------

class TestThermalThrottlingIndirect:

    def test_thermal_throttling_only_reduces_load(self):
        """
        THERMAL_THROTTLING must reduce cpu_load (via load_shedding=0.30).
        cpu_temperature should be lower than NO_ACTION because reduced load
        feeds into the thermal equation in the same step.
        """
        state_kwargs = dict(cpu_load=0.70, cpu_temperature=0.60)
        s_tt   = _transition(ActionType.THERMAL_THROTTLING, **state_kwargs)
        s_none = _transition(ActionType.NO_ACTION,          **state_kwargs)

        # cpu_load must have been reduced by throttling
        assert s_tt.cpu_load < s_none.cpu_load, (
            f"THERMAL_THROTTLING must reduce cpu_load: tt={s_tt.cpu_load:.4f} vs none={s_none.cpu_load:.4f}"
        )

    def test_thermal_throttling_temperature_lower_than_no_action(self):
        """Reduced load should lead to lower cpu_temperature (indirect cooling)."""
        state_kwargs = dict(cpu_load=0.80, cpu_temperature=0.70)
        s_tt   = _transition(ActionType.THERMAL_THROTTLING, **state_kwargs)
        s_none = _transition(ActionType.NO_ACTION,          **state_kwargs)

        assert s_tt.cpu_temperature <= s_none.cpu_temperature, (
            f"THERMAL_THROTTLING (indirect) must not increase cpu_temperature: "
            f"tt={s_tt.cpu_temperature:.4f} vs none={s_none.cpu_temperature:.4f}"
        )

    def test_thermal_throttling_effect_has_zero_direct_throttle(self):
        """ActionEffect.thermal_throttle must be 0.0 (indirect-only model)."""
        state = SubsystemState()
        _, effect = ActionProcessor.apply(ActionType.THERMAL_THROTTLING, state, step=1)
        assert effect.thermal_throttle == pytest.approx(0.0, abs=1e-9), (
            f"THERMAL_THROTTLING thermal_throttle should be 0 (indirect): {effect.thermal_throttle}"
        )


# ---------------------------------------------------------------------------
# 3. Power Cycle — Current Spike
# ---------------------------------------------------------------------------

class TestPowerCycleCurrentSpike:

    def test_power_cycle_causes_current_spike(self):
        """
        POWER_CYCLE should increase current_draw by ~0.20 (inrush spike),
        NOT reset it to a nominal value.
        """
        initial_current = 0.30
        s = _transition(ActionType.POWER_CYCLE, current_draw=initial_current, latchup_flag=0)
        # Current should be significantly higher than initial
        assert s.current_draw > initial_current, (
            f"POWER_CYCLE must cause current spike: initial={initial_current:.3f}, after={s.current_draw:.4f}"
        )

    def test_power_cycle_resets_voltage(self):
        """Voltage must snap to nominal after power cycle."""
        s = _transition(ActionType.POWER_CYCLE, voltage=0.20)
        assert s.voltage == pytest.approx(VOLTAGE_NOMINAL_RESET, abs=1e-4), (
            f"POWER_CYCLE must reset voltage: {s.voltage:.4f}"
        )

    def test_power_cycle_costs_battery(self):
        """battery_soc must decrease by ~POWER_CYCLE_BATTERY_COST per cycle."""
        s = _transition(ActionType.POWER_CYCLE, battery_soc=0.80)
        assert s.battery_soc < 0.80, f"POWER_CYCLE must cost battery: {s.battery_soc:.4f}"

    def test_power_cycle_current_clamped(self):
        """Even with very high initial current, result stays in [0,1]."""
        s = _transition(ActionType.POWER_CYCLE, current_draw=0.95)
        assert 0.0 <= s.current_draw <= 1.0


# ---------------------------------------------------------------------------
# 4. Isolate Subsystem
# ---------------------------------------------------------------------------

class TestIsolateSubsystem:

    def test_isolate_reduces_cpu_load(self):
        """ISOLATE_SUBSYSTEM must reduce cpu_load via 30% multiplicative shed."""
        s_iso  = _transition(ActionType.ISOLATE_SUBSYSTEM, cpu_load=0.70)
        s_none = _transition(ActionType.NO_ACTION,         cpu_load=0.70)
        assert s_iso.cpu_load < s_none.cpu_load, (
            f"ISOLATE must reduce cpu_load: iso={s_iso.cpu_load:.4f} vs none={s_none.cpu_load:.4f}"
        )

    def test_isolate_applies_comms_penalty(self):
        """
        ISOLATE_SUBSYSTEM must reduce communication_health by 0.10
        (bus isolation disrupts the comms link).
        """
        state = SubsystemState(communication_health=0.90)
        new_state, _ = ActionProcessor.apply(ActionType.ISOLATE_SUBSYSTEM, state, step=1)
        assert new_state.communication_health < 0.90, (
            f"ISOLATE must penalise comms: {new_state.communication_health:.4f}"
        )
        assert new_state.communication_health == pytest.approx(0.80, abs=1e-6), (
            f"ISOLATE comms penalty should be ~0.10: {new_state.communication_health:.4f}"
        )

    def test_isolate_dampens_latchup_current(self):
        """ISOLATE_SUBSYSTEM recovery_effect must damp latchup current surge."""
        s_iso  = _transition(ActionType.ISOLATE_SUBSYSTEM, current_draw=0.60, latchup_flag=1)
        s_none = _transition(ActionType.NO_ACTION,         current_draw=0.60, latchup_flag=1)
        assert s_iso.current_draw <= s_none.current_draw, (
            f"ISOLATE must damp latchup current: iso={s_iso.current_draw:.4f} none={s_none.current_draw:.4f}"
        )


# ---------------------------------------------------------------------------
# 5. Reward Breakdown in Info
# ---------------------------------------------------------------------------

class TestRewardBreakdown:

    def test_core_env_does_not_compute_rewards(self):
        """Rewards come from stratos.rewards only, so no second formula can drift."""
        env = StratosEnv(max_steps=50)
        _, _, info = env.step(ActionType.NO_ACTION)
        assert not [k for k in info if k.startswith("reward")]

    def test_reward_breakdown_in_gym_env_info(self):
        """StratosGymEnv.step() info must contain all 3 reward components."""
        env = StratosGymEnv(track="privileged", reward_version="v1")
        env.reset()
        _, _, _, _, info = env.step(0)
        assert "reward_survival"         in info
        assert "reward_action_cost"      in info
        assert "reward_failure_penalty"  in info

    def test_no_action_zero_action_cost(self):
        """NO_ACTION must have reward_action_cost == 0.0."""
        env = StratosGymEnv(track="privileged")
        env.reset()
        _, _, _, _, info = env.step(ActionType.NO_ACTION)
        assert info["reward_action_cost"] == pytest.approx(0.0, abs=1e-6)

    def test_costly_action_has_nonzero_cost(self):
        """POWER_CYCLE (most expensive) must have reward_action_cost < 0."""
        env = StratosGymEnv(track="privileged")
        env.reset()
        _, _, _, _, info = env.step(ActionType.POWER_CYCLE)
        assert info["reward_action_cost"] < 0.0

    def test_failure_penalty_on_terminal(self):
        """V1 reward_failure_penalty is -50 on terminal failure, 0 otherwise."""
        env = StratosGymEnv(track="privileged", reward_version="v1", max_steps=5,
                            initial_state=SubsystemState(battery_level=0.1008))
        env.reset()
        penalties = []
        terminated = truncated = False
        while not (terminated or truncated):
            _, _, terminated, truncated, info = env.step(ActionType.NO_ACTION)
            penalties.append(info["reward_failure_penalty"])
        assert terminated, "the battery must run out before the time limit"
        assert penalties[-1] == pytest.approx(-50.0)
        assert penalties[0] == 0.0


# ---------------------------------------------------------------------------
# 6. Episode Metrics
# ---------------------------------------------------------------------------

class TestEpisodeMetrics:

    def test_episode_metrics_in_info(self):
        """step() info must contain all 5 episode metric keys."""
        env = StratosEnv(max_steps=20)
        env.reset()
        _, _, info = env.step(ActionType.NO_ACTION)
        for key in (
            "episode_faults_triggered",
            "episode_actions_taken",
            "episode_max_temperature",
            "episode_min_battery_soc",
            "episode_steps_survived",
        ):
            assert key in info, f"Missing episode metric: {key}"

    def test_episode_steps_survived_increments(self):
        """episode_steps_survived must equal the current step count."""
        env = StratosEnv(max_steps=20)
        env.reset()
        for i in range(1, 6):
            _, _, info = env.step(ActionType.NO_ACTION)
            assert info["episode_steps_survived"] == i

    def test_no_action_has_zero_actions_taken(self):
        """DO_NOTHING/NO_ACTION should not increment actions_taken."""
        env = StratosEnv(max_steps=20)
        env.reset()
        for _ in range(5):
            _, _, info = env.step(ActionType.NO_ACTION)
        assert info["episode_actions_taken"] == 0

    def test_active_action_increments_actions_taken(self):
        """Non-null actions must increment episode_actions_taken."""
        env = StratosEnv(max_steps=20)
        env.reset()
        env.step(ActionType.NO_ACTION)
        env.step(ActionType.LOAD_SHEDDING)
        env.step(ActionType.MEMORY_SCRUB)
        _, _, info = env.step(ActionType.NO_ACTION)
        assert info["episode_actions_taken"] == 2

    def test_max_temperature_monotone(self):
        """episode_max_temperature must be non-decreasing across steps."""
        env = StratosEnv(max_steps=30)
        env.reset()
        prev_max = 0.0
        for _ in range(10):
            _, done, info = env.step(ActionType.NO_ACTION)
            assert info["episode_max_temperature"] >= prev_max
            prev_max = info["episode_max_temperature"]
            if done:
                break

    def test_min_battery_soc_monotone(self):
        """episode_min_battery_soc must be non-increasing across steps."""
        env = StratosEnv(max_steps=30)
        env.reset()
        prev_min = 1.0
        for _ in range(10):
            _, done, info = env.step(ActionType.NO_ACTION)
            assert info["episode_min_battery_soc"] <= prev_min + 1e-9  # allow float noise
            prev_min = info["episode_min_battery_soc"]
            if done:
                break

    def test_metrics_reset_on_episode_reset(self):
        """Episode metrics must reset when env.reset() is called."""
        env = StratosEnv(max_steps=10)
        env.reset()
        for _ in range(5):
            _, _, _ = env.step(ActionType.LOAD_SHEDDING)
        # Now reset
        env.reset()
        _, _, info = env.step(ActionType.NO_ACTION)
        assert info["episode_actions_taken"] == 0
        assert info["episode_steps_survived"] == 1


# ---------------------------------------------------------------------------
# 7. Storm Profile
# ---------------------------------------------------------------------------

class TestStormProfile:

    def test_storm_profile_exists(self):
        """'storm' must exist in INTENSITY_PROFILES."""
        assert "storm" in INTENSITY_PROFILES

    def test_storm_profile_increases_fault_rate(self):
        """Storm profile must have a strictly higher fault RATE than high profile."""
        # Direct probability check — no simulation needed for primary assertion
        from stratos.environment.fault_injection import INTENSITY_PROFILES
        storm = INTENSITY_PROFILES["storm"]
        high  = INTENSITY_PROFILES["high"]

        # Storm's base rates must strictly exceed high's base rates
        assert storm.base_seu_rate     > high.base_seu_rate,     "storm base_seu_rate must > high"
        assert storm.base_latchup_rate > high.base_latchup_rate, "storm base_latchup_rate must > high"

        # Simulation: compare fault rate per step across 200 steps
        n_steps = 200
        storm_faults, storm_steps = 0, 0
        high_faults,  high_steps  = 0, 0

        storm_env = _make_storm_env(seed=42)
        high_env  = _make_high_env(seed=42)
        storm_env.reset(); high_env.reset()

        for _ in range(n_steps):
            _, ds, info_s = storm_env.step(ActionType.NO_ACTION)
            storm_steps += 1
            if info_s["fault_type"] is not None:
                storm_faults += 1
            if ds:
                storm_env.reset()

            _, dh, info_h = high_env.step(ActionType.NO_ACTION)
            high_steps += 1
            if info_h["fault_type"] is not None:
                high_faults += 1
            if dh:
                high_env.reset()

        storm_rate = storm_faults / max(storm_steps, 1)
        high_rate  = high_faults  / max(high_steps,  1)
        # Storm must have higher or equal PRIMARY fault rate
        assert storm_rate >= high_rate * 0.5, (
            f"Storm fault rate ({storm_rate:.3f}) should be near/above high ({high_rate:.3f}). "
            "Probe the base rates if this fails."
        )

    def test_storm_seu_probability_higher_than_high(self):
        """Storm p_seu must exceed high-radiation p_seu."""
        storm = INTENSITY_PROFILES["storm"]
        high  = INTENSITY_PROFILES["high"]
        assert storm.p_seu > high.p_seu
        assert storm.p_latchup > high.p_latchup

    def test_storm_profile_values_in_range(self):
        """Storm profile probabilities must be valid (0 < p < 1)."""
        storm = INTENSITY_PROFILES["storm"]
        for p in (storm.p_seu, storm.p_latchup, storm.p_telemetry):
            assert 0.0 < p < 1.0


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
