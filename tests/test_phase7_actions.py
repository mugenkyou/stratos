"""
STRATOS — Phase 3: 7-Action Control System Tests
tests/test_phase7_actions.py

Validates all 7 actions, their physics effects, Gymnasium compatibility,
long-run random-policy stability, and backward-compat aliases.
"""

import pytest
import numpy as np

from stratos.environment.actions import ActionType, ActionProcessor, ActionEffect
from stratos.environment.state_model import (
    SubsystemState, StateTransition,
    VOLTAGE_NOMINAL_RESET, CURRENT_DRAW_NOMINAL_RESET,
    ETA_MEMORY_DAMAGE, MU_MEMORY_REPAIR,
    clamp,
)
from stratos.environment import StratosEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
from stratos.environment.gym_env import StratosGymEnv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state(**kwargs) -> SubsystemState:
    return SubsystemState(**kwargs)


def _apply(action: ActionType, **kwargs):
    state = _state(**kwargs)
    new_state, effect = ActionProcessor.apply(action, state, step=1)
    return new_state, effect, state


def _transition(action: ActionType, **kwargs) -> SubsystemState:
    state = _state(**kwargs)
    _, effect = ActionProcessor.apply(action, state, step=1)
    return StateTransition.step(state, rng=None, action_effect=effect)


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
# 1. Action space
# ---------------------------------------------------------------------------

class TestActionSpace:

    def test_action_space_size(self):
        """Gym environment must expose Discrete(8)."""
        env = StratosGymEnv(track="privileged")
        assert env.action_space.n == 8

    def test_all_7_actions_are_valid(self):
        """ActionProcessor must accept all 7 canonical integer values."""
        state = SubsystemState()
        for i in range(8):
            _, effect = ActionProcessor.apply(i, state, step=i)
            assert effect.action_type == ActionType(i)

    def test_action_space_size_utility(self):
        """action_space_size() must return 7."""
        assert ActionProcessor.action_space_size() == 8

    def test_invalid_action_raises(self):
        """Actions outside 0–6 must raise ValueError."""
        with pytest.raises((ValueError, KeyError)):
            ActionProcessor.apply(99, SubsystemState(), step=0)


# ---------------------------------------------------------------------------
# 2. Backward-compat aliases
# ---------------------------------------------------------------------------

class TestAliases:

    def test_do_nothing_is_zero(self):
        assert ActionType.DO_NOTHING == 0
        assert ActionType.NO_ACTION  == 0

    def test_reset_cpu_is_subsystem_reset(self):
        assert ActionType.RESET_CPU == ActionType.SUBSYSTEM_RESET == 1

    def test_reduce_load_is_load_shedding(self):
        assert ActionType.REDUCE_LOAD == ActionType.LOAD_SHEDDING == 3

    def test_cooling_mode_is_thermal_throttling(self):
        assert ActionType.COOLING_MODE == ActionType.THERMAL_THROTTLING == 5

    def test_alias_dispatch_produces_same_state(self):
        """Dispatching via alias vs canonical name must give identical results."""
        state = SubsystemState(temperature=0.60)
        s_alias, _ = ActionProcessor.apply(ActionType.COOLING_MODE, state, step=1)
        s_canon, _ = ActionProcessor.apply(ActionType.THERMAL_THROTTLING, state, step=1)
        assert s_alias.temperature == pytest.approx(s_canon.temperature)


# ---------------------------------------------------------------------------
# 3. Individual action physics
# ---------------------------------------------------------------------------

class TestActionPhysics:

    def test_memory_scrub_repairs_memory(self):
        """MEMORY_SCRUB must increase memory_integrity via StateTransition."""
        s = _transition(
            ActionType.MEMORY_SCRUB,
            memory_integrity=0.50, seu_flag=0,
        )
        # Physics: repair = MU_MEMORY_REPAIR = 0.20 → integrity should rise
        assert s.memory_integrity > 0.50, (
            f"MEMORY_SCRUB must repair memory: got {s.memory_integrity:.4f}"
        )

    def test_memory_scrub_effect_has_flag(self):
        """ActionEffect.memory_scrub must be True for MEMORY_SCRUB."""
        _, effect, _ = _apply(ActionType.MEMORY_SCRUB, memory_integrity=0.70)
        assert effect.memory_scrub is True

    def test_load_shedding_reduces_cpu_load(self):
        """LOAD_SHEDDING must reduce cpu_load vs NO_ACTION."""
        s_shed = _transition(ActionType.LOAD_SHEDDING, cpu_load=0.70)
        s_none = _transition(ActionType.NO_ACTION,     cpu_load=0.70)
        assert s_shed.cpu_load < s_none.cpu_load, (
            f"LOAD_SHEDDING must reduce cpu_load: shed={s_shed.cpu_load:.4f}, none={s_none.cpu_load:.4f}"
        )

    def test_load_shedding_effect_value(self):
        """ActionEffect.load_shedding must be 0.30 for LOAD_SHEDDING."""
        _, effect, _ = _apply(ActionType.LOAD_SHEDDING)
        assert effect.load_shedding == pytest.approx(0.30, abs=1e-6)

    def test_power_cycle_resets_voltage(self):
        """POWER_CYCLE must snap voltage back to VOLTAGE_NOMINAL_RESET."""
        s = _transition(ActionType.POWER_CYCLE, voltage=0.30, current_draw=0.90)
        assert s.voltage == pytest.approx(VOLTAGE_NOMINAL_RESET, abs=1e-4), (
            f"POWER_CYCLE must reset voltage: got {s.voltage:.4f}"
        )

    def test_power_cycle_resets_current(self):
        """POWER_CYCLE must cause a current SPIKE (inrush), not reset to nominal."""
        initial_current = 0.30
        s = _transition(ActionType.POWER_CYCLE, current_draw=initial_current, latchup_flag=0)
        # Power cycle causes inrush current spike (+0.20 before clamp)
        assert s.current_draw > initial_current, (
            f"POWER_CYCLE must cause current spike: initial={initial_current:.3f}, after={s.current_draw:.4f}"
        )

    def test_power_cycle_costs_battery(self):
        """POWER_CYCLE must reduce battery_soc."""
        s = _transition(ActionType.POWER_CYCLE, battery_soc=0.80)
        assert s.battery_soc < 0.80, f"POWER_CYCLE must cost battery: {s.battery_soc:.4f}"

    def test_power_cycle_effect_flag(self):
        """ActionEffect.power_cycle must be True for POWER_CYCLE."""
        _, effect, _ = _apply(ActionType.POWER_CYCLE)
        assert effect.power_cycle is True

    def test_thermal_throttle_reduces_cpu_temperature(self):
        """THERMAL_THROTTLING must reduce cpu_temperature vs NO_ACTION."""
        s_tt   = _transition(ActionType.THERMAL_THROTTLING, cpu_temperature=0.80, cpu_load=0.50)
        s_none = _transition(ActionType.NO_ACTION,          cpu_temperature=0.80, cpu_load=0.50)
        assert s_tt.cpu_temperature < s_none.cpu_temperature, (
            f"THERMAL_THROTTLING must reduce cpu_temperature: "
            f"tt={s_tt.cpu_temperature:.4f}, none={s_none.cpu_temperature:.4f}"
        )

    def test_thermal_throttle_effect_value(self):
        """ActionEffect.thermal_throttle must be 0.0 (indirect-only cooling)."""
        _, effect, _ = _apply(ActionType.THERMAL_THROTTLING)
        assert effect.thermal_throttle == pytest.approx(0.0, abs=1e-9)

    def test_isolate_subsystem_high_recovery(self):
        """ISOLATE_SUBSYSTEM must damp latchup current surge via recovery_effect."""
        # High latchup_flag → large current normally; isolation should reduce it
        s_iso  = _transition(ActionType.ISOLATE_SUBSYSTEM, current_draw=0.60, latchup_flag=1)
        s_none = _transition(ActionType.NO_ACTION,         current_draw=0.60, latchup_flag=1)
        assert s_iso.current_draw <= s_none.current_draw, (
            f"ISOLATE_SUBSYSTEM must damp latchup surge: "
            f"iso={s_iso.current_draw:.4f}, none={s_none.current_draw:.4f}"
        )

    def test_isolate_effect_recovery(self):
        """ActionEffect.recovery_effect must be 0.40 for ISOLATE_SUBSYSTEM."""
        _, effect, _ = _apply(ActionType.ISOLATE_SUBSYSTEM)
        assert effect.recovery_effect == pytest.approx(0.40, abs=1e-6)

    def test_subsystem_reset_restores_cpu(self):
        """SUBSYSTEM_RESET must increase cpu_health."""
        s_reset = _apply(ActionType.SUBSYSTEM_RESET, cpu_health=0.30)[0]
        assert s_reset.cpu_health > 0.30, (
            f"SUBSYSTEM_RESET must restore cpu_health: {s_reset.cpu_health:.4f}"
        )


# ---------------------------------------------------------------------------
# 4. State bounds — all 7 actions
# ---------------------------------------------------------------------------

class TestStateBounds:

    @pytest.mark.parametrize("action", list(range(8)))
    def test_action_does_not_break_bounds(self, action):
        """Every action must leave all state variables in [0, 1]."""
        state = SubsystemState(
            battery_level=0.80, temperature=0.50, cpu_health=0.70,
            communication_health=0.80, cpu_load=0.50, memory_integrity=0.80,
            battery_soc=0.80, current_draw=0.40, voltage=0.85,
        )
        _, effect = ActionProcessor.apply(action, state, step=1)
        next_state = StateTransition.step(state, rng=None, action_effect=effect)
        for k, v in next_state.as_dict().items():
            assert 0.0 <= float(v) <= 1.0, (
                f"Action {action}: state.{k}={v} out of [0, 1]"
            )

    @pytest.mark.parametrize("action", list(range(8)))
    def test_action_at_extreme_state_stays_bounded(self, action):
        """Actions on boundary states must not produce invalid output."""
        # Stressed state: low battery, high temp, low memory
        state = SubsystemState(
            battery_level=0.02, temperature=0.88, cpu_health=0.20,
            communication_health=0.15, battery_soc=0.05,
            current_draw=0.90, cpu_temperature=0.90, memory_integrity=0.10,
        )
        _, effect = ActionProcessor.apply(action, state, step=1)
        next_state = StateTransition.step(state, rng=None, action_effect=effect)
        for k, v in next_state.as_dict().items():
            assert 0.0 <= float(v) <= 1.0, (
                f"Stressed state + action {action}: {k}={v} out of [0,1]"
            )


# ---------------------------------------------------------------------------
# 5. Long-run random-policy stability
# ---------------------------------------------------------------------------

class TestLongRunRandomPolicy:

    def test_random_action_no_seed_stays_bounded(self):
        """5000-step random policy (no seed) must keep all obs in [0, 1]."""
        rng = np.random.default_rng(0)
        env = StratosEnv(max_steps=5000)
        env.reset()
        for step in range(5000):
            action = int(rng.integers(0, 7))
            obs, done, _ = env.step(action)
            for k, v in obs.items():
                if k.endswith("_severity") or k == "severity_level_total":
                    assert v in range(16)    # integer levels: 0-3 per fault, not a fraction
                elif isinstance(v, (int, float)):
                    assert np.isfinite(v), f"Step {step}: {k}={v} non-finite"
                    assert 0.0 <= v <= 1.0, f"Step {step}: {k}={v} out of [0,1]"
            if done:
                break

    def test_random_action_seeded_stays_bounded(self):
        """5000-step seeded env with random policy must stay bounded."""
        policy_rng = np.random.default_rng(7)
        env = _make_seeded_env(seed=7)
        env.reset()
        for step in range(5000):
            action = int(policy_rng.integers(0, 8))
            obs, done, _ = env.step(action)
            for k, v in obs.items():
                if k.endswith("_severity") or k == "severity_level_total":
                    assert v in range(16)    # integer levels: 0-3 per fault, not a fraction
                elif isinstance(v, (int, float)):
                    assert np.isfinite(v), f"Step {step}: {k}={v} non-finite"
                    assert 0.0 <= v <= 1.0, f"Step {step}: {k}={v} out of [0,1]"
            if done:
                break

    def test_gym_random_action_stays_bounded(self):
        """Gym wrapper random sampling must keep obs in Box bounds for 1000 steps."""
        env = StratosGymEnv(track="privileged")
        obs, _ = env.reset()
        for step in range(1000):
            action = env.action_space.sample()
            obs, _, terminated, truncated, _ = env.step(action)
            assert env.observation_space.contains(obs), (
                f"Step {step}: obs out of observation_space"
            )
            if terminated or truncated:
                obs, _ = env.reset()


# ---------------------------------------------------------------------------
# 6. Reproducibility with new actions
# ---------------------------------------------------------------------------

class TestReproducibility:

    def test_same_seed_same_trajectory_random_policy(self):
        """Two seeded envs with same policy seed must produce identical trajectories."""
        env_a = _make_seeded_env(seed=3)
        env_b = _make_seeded_env(seed=3)
        env_a.reset(); env_b.reset()
        rng = np.random.default_rng(0)
        for _ in range(40):
            action = int(rng.integers(0, 7))
            obs_a, da, _ = env_a.step(action)
            # Reset rng to same state for env_b
            rng2 = np.random.default_rng(0)
            # Use fixed action sequence instead
            obs_b, db, _ = env_b.step(action)
            for key in ("voltage", "cpu_temperature", "memory_integrity"):
                assert obs_a[key] == pytest.approx(obs_b[key], abs=1e-10), (
                    f"Seed mismatch at key={key}"
                )
            if da or db:
                break


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
