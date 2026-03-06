"""
STRATOS — Phase 3: Action and Intervention System
tests/test_phase3.py

Validates:
  1. Action mechanics    — each action changes state in the expected direction
  2. Action trade-offs   — side effects are present and correct
  3. Action logging      — recorded in history with correct fields
  4. Policy comparison   — heuristic outlasts no-action under high radiation
  5. Backward compat     — all Phase 1+2 tests pass; action=None → DO_NOTHING
"""

import pytest

from stratos.environment import (
    StratosEnv,
    SubsystemState,
    StateBounds,
    FaultInjector,
    RadiationProfile,
    INTENSITY_PROFILES,
    ActionType,
    ActionProcessor,
)


# ---------------------------------------------------------------------------
# Shared fixtures / helpers
# ---------------------------------------------------------------------------

def _clean_env() -> StratosEnv:
    """Deterministic Phase 1 environment — no faults, no injector."""
    return StratosEnv(max_steps=2000)


def _high_rad_env(seed: int = 42) -> StratosEnv:
    """High-radiation environment with a fixed seed."""
    p = INTENSITY_PROFILES["high"]
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosEnv(fault_injector=FaultInjector(profile), max_steps=2000)


def _apply_once(action: ActionType, **state_kwargs) -> SubsystemState:
    """Apply one action to a custom state and return the result."""
    state = SubsystemState(**state_kwargs)
    new_state, _ = ActionProcessor.apply(action, state, step=1)
    return new_state


# Simple heuristic policy used in comparison tests
def heuristic_policy(obs: dict) -> ActionType:
    if obs["temperature"] > 0.70:
        return ActionType.COOLING_MODE
    elif obs["cpu_health"] < 0.50:
        return ActionType.RESET_CPU
    elif obs["temperature"] > 0.55:
        return ActionType.REDUCE_LOAD
    return ActionType.DO_NOTHING


# Random policy (deterministic round-robin for testing)
def roundrobin_policy(obs: dict, counter=[0]) -> ActionType:
    action = ActionType(counter[0] % ActionProcessor.action_space_size())
    counter[0] += 1
    return action


# ---------------------------------------------------------------------------
# 1. Action mechanics — correct directional effects
# ---------------------------------------------------------------------------

class TestActionMechanics:

    def test_do_nothing_is_noop(self):
        base = SubsystemState(battery_level=0.8, temperature=0.4,
                              cpu_health=0.7, communication_health=0.9)
        result, effect = ActionProcessor.apply(ActionType.DO_NOTHING, base, step=1)
        assert result.battery_level        == pytest.approx(base.battery_level)
        assert result.temperature          == pytest.approx(base.temperature)
        assert result.cpu_health           == pytest.approx(base.cpu_health)
        assert result.communication_health == pytest.approx(base.communication_health)
        assert effect.delta_battery     == 0.0
        assert effect.delta_temperature == 0.0
        assert effect.delta_cpu         == 0.0
        assert effect.delta_comms       == 0.0

    def test_reduce_load_lowers_temp(self):
        result = _apply_once(ActionType.REDUCE_LOAD, battery_level=0.8,
                             temperature=0.6, cpu_health=0.7, communication_health=0.9)
        assert result.temperature < 0.6, "REDUCE_LOAD must lower temperature."

    def test_reduce_load_recovers_cpu(self):
        result = _apply_once(ActionType.REDUCE_LOAD, battery_level=0.8,
                             temperature=0.6, cpu_health=0.7, communication_health=0.9)
        assert result.cpu_health > 0.7, "REDUCE_LOAD must partially recover cpu_health."

    def test_reset_cpu_restores_health(self):
        result = _apply_once(ActionType.RESET_CPU, battery_level=0.8,
                             temperature=0.4, cpu_health=0.3, communication_health=0.9)
        assert result.cpu_health > 0.3, "RESET_CPU must restore cpu_health."

    def test_cooling_mode_lowers_temp(self):
        result = _apply_once(ActionType.COOLING_MODE, battery_level=0.9,
                             temperature=0.7, cpu_health=0.8, communication_health=0.9)
        assert result.temperature < 0.7, "COOLING_MODE must reduce temperature."

    def test_int_action_resolves_correctly(self):
        """ActionType integer values must resolve to the correct action."""
        state = SubsystemState()
        new_a, _ = ActionProcessor.apply(ActionType.COOLING_MODE, state, step=1)
        new_b, _ = ActionProcessor.apply(5, state, step=1)  # 5 = THERMAL_THROTTLING
        assert new_a.temperature == pytest.approx(new_b.temperature)

    def test_none_action_is_do_nothing(self):
        """Passing action=None to env.step() must behave as DO_NOTHING."""
        env = _clean_env()
        env.reset()
        obs_a, _, info_a = env.step(action=None)
        assert info_a["action"] == "NO_ACTION"   # canonical name (DO_NOTHING alias)

    def test_all_states_remain_bounded(self):
        """No action must push any variable outside [0, 1]."""
        for action in ActionType:
            result = _apply_once(action, battery_level=0.05, temperature=0.95,
                                 cpu_health=0.05, communication_health=0.05)
            assert 0.0 <= result.battery_level        <= 1.0
            assert 0.0 <= result.temperature          <= 1.0
            assert 0.0 <= result.cpu_health           <= 1.0
            assert 0.0 <= result.communication_health <= 1.0


# ---------------------------------------------------------------------------
# 2. Trade-offs — side effects are present
# ---------------------------------------------------------------------------

class TestActionTradeoffs:

    def test_reduce_load_costs_battery(self):
        result = _apply_once(ActionType.REDUCE_LOAD, battery_level=0.8,
                             temperature=0.6, cpu_health=0.7, communication_health=0.9)
        assert result.battery_level < 0.8, "REDUCE_LOAD must drain battery slightly."

    def test_reset_cpu_costs_battery(self):
        result = _apply_once(ActionType.RESET_CPU, battery_level=0.8,
                             temperature=0.4, cpu_health=0.3, communication_health=0.9)
        assert result.battery_level < 0.8, "RESET_CPU power spike must drain battery."

    def test_reset_cpu_dips_comms(self):
        result = _apply_once(ActionType.RESET_CPU, battery_level=0.8,
                             temperature=0.4, cpu_health=0.3, communication_health=0.9)
        assert result.communication_health < 0.9, (
            "RESET_CPU must temporarily degrade communication_health."
        )

    def test_cooling_mode_costs_battery(self):
        result = _apply_once(ActionType.COOLING_MODE, battery_level=0.9,
                             temperature=0.7, cpu_health=0.8, communication_health=0.9)
        assert result.battery_level < 0.9, "COOLING_MODE must draw extra battery."

    def test_cooling_mode_hurts_low_battery(self):
        """Cooling mode on a near-depleted battery should reduce it further."""
        result = _apply_once(ActionType.COOLING_MODE, battery_level=0.12,
                             temperature=0.7, cpu_health=0.8, communication_health=0.9)
        assert result.battery_level < 0.12

    def test_reset_cpu_bad_for_low_comms(self):
        """Applying RESET_CPU when comms are already low makes them worse."""
        result = _apply_once(ActionType.RESET_CPU, battery_level=0.6,
                             temperature=0.4, cpu_health=0.2, communication_health=0.15)
        assert result.communication_health < 0.15, (
            "RESET_CPU comms penalty must apply even at low comms."
        )

    def test_cooling_mode_stronger_than_reduce_load(self):
        """COOLING_MODE must reduce temperature more than REDUCE_LOAD."""
        state_kwargs = dict(battery_level=0.9, temperature=0.7,
                            cpu_health=0.8, communication_health=0.9)
        r_rl = _apply_once(ActionType.REDUCE_LOAD,  **state_kwargs)
        r_cm = _apply_once(ActionType.COOLING_MODE, **state_kwargs)
        assert r_cm.temperature < r_rl.temperature, (
            "COOLING_MODE must achieve a larger temperature reduction than REDUCE_LOAD."
        )


# ---------------------------------------------------------------------------
# 3. Action logging
# ---------------------------------------------------------------------------

class TestActionLogging:

    def test_action_logged_in_history(self):
        env = _clean_env()
        env.reset()
        env.step(ActionType.COOLING_MODE)
        record = env.history[1]
        assert record["action"] == "THERMAL_THROTTLING"  # COOLING_MODE alias

    def test_action_delta_fields_present(self):
        env = _clean_env()
        env.reset()
        env.step(ActionType.RESET_CPU)
        record = env.history[1]
        assert "action_delta_battery" in record
        assert "action_delta_temp"    in record
        assert "action_delta_cpu"     in record
        assert "action_delta_comms"   in record

    def test_do_nothing_has_zero_deltas(self):
        env = _clean_env()
        env.reset()
        env.step(ActionType.DO_NOTHING)
        rec = env.history[1]
        assert rec["action_delta_battery"] == pytest.approx(0.0)
        assert rec["action_delta_temp"]    == pytest.approx(0.0)
        assert rec["action_delta_cpu"]     == pytest.approx(0.0)
        assert rec["action_delta_comms"]   == pytest.approx(0.0)

    def test_info_contains_action(self):
        env = _clean_env()
        env.reset()
        _, _, info = env.step(ActionType.REDUCE_LOAD)
        assert info["action"] == "LOAD_SHEDDING"   # REDUCE_LOAD alias

    def test_step0_action_is_none(self):
        """The initial reset record (step 0) has no action."""
        env = _clean_env()
        env.reset()
        assert env.history[0]["action"] is None

    def test_all_action_types_loggable(self):
        env = _clean_env()
        env.reset()
        for action in ActionType:
            _, done, info = env.step(action)
            assert info["action"] == action.name
            if done:
                break


# ---------------------------------------------------------------------------
# 4. Policy comparison
# ---------------------------------------------------------------------------

class TestPolicyComparison:

    def _run_steps(self, env: StratosEnv, policy, max_steps: int) -> int:
        env.run(max_steps=max_steps, policy=policy)
        return env.step_count

    def test_heuristic_outlasts_no_action_under_high_radiation(self):
        """
        Under high radiation, a simple temperature/CPU-reactive heuristic
        must survive longer than doing nothing.
        """
        no_action_steps = self._run_steps(
            _high_rad_env(seed=42), policy=None, max_steps=2000
        )
        heuristic_steps = self._run_steps(
            _high_rad_env(seed=42), policy=heuristic_policy, max_steps=2000
        )
        assert heuristic_steps > no_action_steps, (
            f"Heuristic ({heuristic_steps} steps) must outlast no-action "
            f"({no_action_steps} steps) under high radiation."
        )

    def test_no_action_baseline_fails_under_high_radiation(self):
        """No-action under high radiation must terminate before max_steps."""
        env = _high_rad_env(seed=0)
        history = env.run(max_steps=2000, policy=None)
        assert history[-1]["done"] is True
        assert env.step_count < 2000

    def test_run_accepts_policy_callable(self):
        env = _clean_env()
        history = env.run(max_steps=100, policy=heuristic_policy)
        assert len(history) >= 1

    def test_run_with_none_policy_is_no_action(self):
        """run(policy=None) must produce same result as all DO_NOTHING steps."""
        env_a = _clean_env()
        h_a = env_a.run(max_steps=200, policy=None)

        env_b = _clean_env()
        h_b = env_b.run(max_steps=200, policy=lambda obs: ActionType.DO_NOTHING)

        assert len(h_a) == len(h_b)
        for ra, rb in zip(h_a, h_b):
            for key in ("battery_level", "temperature", "cpu_health", "communication_health"):
                assert ra[key] == pytest.approx(rb[key], abs=1e-12)

    def test_reproducibility_with_heuristic(self):
        """Same seed + same heuristic must give identical trajectories."""
        h_a = _high_rad_env(seed=7).run(max_steps=500, policy=heuristic_policy)
        h_b = _high_rad_env(seed=7).run(max_steps=500, policy=heuristic_policy)
        assert len(h_a) == len(h_b)
        for ra, rb in zip(h_a, h_b):
            for key in ("battery_level", "temperature", "cpu_health", "communication_health"):
                assert ra[key] == pytest.approx(rb[key], abs=1e-12)


# ---------------------------------------------------------------------------
# 5. Backward compatibility
# ---------------------------------------------------------------------------

class TestBackwardCompatibility:

    def test_no_action_produces_same_result_as_phase2(self):
        """
        Calling step(action=None) every step must produce the same trajectory
        as calling step() with no argument (Phase 2 behaviour).
        """
        env_a = StratosEnv(max_steps=300)
        env_b = StratosEnv(max_steps=300)

        obs_a = env_a.reset()
        obs_b = env_b.reset()

        for _ in range(100):
            obs_a, done_a, _ = env_a.step()      # Phase 2 style
            obs_b, done_b, _ = env_b.step(None)  # Phase 3 explicit None
            for k in obs_a:
                assert obs_a[k] == pytest.approx(obs_b[k], abs=1e-12)
            if done_a or done_b:
                break

    def test_phase1_failure_conditions_still_work(self):
        initial = SubsystemState(battery_level=0.11, temperature=0.85,
                                  cpu_health=0.5, communication_health=0.5)
        bounds = StateBounds(battery_critical=0.10, temperature_max=0.90,
                             cpu_min=0.15, comms_min=0.10)
        env = StratosEnv(initial_state=initial, bounds=bounds, max_steps=500)
        history = env.run(max_steps=500)
        assert history[-1]["done"] is True

    def test_history_has_all_expected_fields(self):
        env = StratosEnv()
        history = env.run(max_steps=50)
        required = {
            "step", "battery_level", "temperature", "cpu_health",
            "communication_health", "done", "failure_reason",
            "fault_type", "fault_subsystem", "fault_magnitude",
            "action", "action_delta_battery", "action_delta_temp",
            "action_delta_cpu", "action_delta_comms",
        }
        for record in history:
            assert required.issubset(record.keys())

    def test_action_space_size(self):
        env = StratosEnv()
        assert env.action_space_size == 7   # 7 actions: NO_ACTION … ISOLATE_SUBSYSTEM


# ---------------------------------------------------------------------------
# Entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
