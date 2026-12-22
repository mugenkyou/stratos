"""
STRATOS — Phase 5: Structured Reward v2 Tests
tests/test_phase11_reward_v2.py

Validates:
  1. Reward increases when faults are resolved
  2. Energy usage penalizes high current draw
  3. Action cost penalty applied correctly
  4. All 5 reward components returned in info
  5. Reward range stays within expected bounds [-3, +1]
  6. Fault severity increases with more active flags
  7. Recovery latency component reflects distance from nominal
  8. v1/v2 switching supported by StratosGymEnv
"""

import pytest
import numpy as np

from stratos.rewards.reward_v2 import (
    MAX_REWARD_PER_STEP, WEIGHTS,
    compute_reward,
    _compute_uptime,
    _compute_fault_severity,
    _compute_energy_usage,
    _compute_recovery_latency,
    _compute_action_cost,
    W1_UPTIME, W2_FAULT_SEVERITY, W3_ENERGY_USAGE,
    W4_RECOVERY_LATENCY, W5_ACTION_COST,
    FAILURE_PENALTY, WEIGHTS,
    _NOMINAL_CPU_TEMP, _NOMINAL_PWR_TEMP, _NOMINAL_BATTERY_SOC,
)
from stratos.environment.actions import ActionType, ACTION_COSTS
from stratos.environment.gym_env import StratosGymEnv


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _obs(
    seu_flag=0.0, latchup_flag=0.0,
    thermal_fault_flag=0.0, memory_fault_flag=0.0, power_fault_flag=0.0,
    cpu_temperature=0.30, power_temperature=0.25,
    battery_soc=0.90, current_draw=0.40,
    **kw
) -> dict:
    """Build a minimal obs dict."""
    return {
        "seu_flag":            seu_flag,
        "latchup_flag":        latchup_flag,
        "thermal_fault_flag":  thermal_fault_flag,
        "memory_fault_flag":   memory_fault_flag,
        "power_fault_flag":    power_fault_flag,
        "cpu_temperature":     cpu_temperature,
        "power_temperature":   power_temperature,
        "battery_soc":         battery_soc,
        "current_draw":        current_draw,
        **kw,
    }


def _nominal_obs() -> dict:
    """All subsystems at nominal, no faults."""
    return _obs()


# ---------------------------------------------------------------------------
# 1. Reward increases when faults are resolved
# ---------------------------------------------------------------------------

class TestRewardIncreasesOnFaultResolution:

    def test_no_fault_higher_than_one_fault(self):
        """Reward with 0 faults must exceed reward with 1 active fault."""
        total_clean, _ = compute_reward(_obs(seu_flag=0.0), ActionType.NO_ACTION, False)
        total_fault, _ = compute_reward(_obs(seu_flag=1.0), ActionType.NO_ACTION, False)
        assert total_clean > total_fault, (
            f"Clean ({total_clean:.4f}) should > fault ({total_fault:.4f})"
        )

    def test_no_fault_higher_than_all_faults(self):
        """Reward with no flags must exceed reward with all 5 flags active."""
        all_flags = _obs(
            seu_flag=1.0, latchup_flag=1.0,
            thermal_fault_flag=1.0, memory_fault_flag=1.0, power_fault_flag=1.0,
        )
        total_clean, _ = compute_reward(_nominal_obs(), ActionType.NO_ACTION, False)
        total_faults, _ = compute_reward(all_flags, ActionType.NO_ACTION, False)
        assert total_clean > total_faults

    def test_uptime_is_1_when_no_faults(self):
        assert _compute_uptime(_nominal_obs()) == pytest.approx(1.0)

    def test_uptime_is_0_when_any_fault_active(self):
        for flag_key in ("seu_flag", "latchup_flag", "thermal_fault_flag",
                         "memory_fault_flag", "power_fault_flag"):
            obs = _obs(**{flag_key: 1.0})
            assert _compute_uptime(obs) == pytest.approx(0.0), (
                f"uptime must be 0 when {flag_key}=1"
            )


# ---------------------------------------------------------------------------
# 2. Energy usage penalizes high current draw
# ---------------------------------------------------------------------------

class TestEnergyPenalty:

    def test_energy_usage_penalizes_high_current(self):
        """Higher current_draw must yield higher energy penalty."""
        obs_lo = _obs(current_draw=0.10)
        obs_hi = _obs(current_draw=0.90)
        penalty_lo = _compute_energy_usage(obs_lo)
        penalty_hi = _compute_energy_usage(obs_hi)
        assert penalty_hi > penalty_lo, (
            f"High current ({penalty_hi:.4f}) must yield higher energy usage than low ({penalty_lo:.4f})"
        )

    def test_energy_usage_in_unit_range(self):
        """_compute_energy_usage must always return [0, 1]."""
        for draw in [0.0, 0.25, 0.50, 0.75, 1.0]:
            val = _compute_energy_usage(_obs(current_draw=draw))
            assert 0.0 <= val <= 1.0, f"energy_usage={val} out of [0,1] at current_draw={draw}"

    def test_energy_component_reflects_current_draw(self):
        """Reward decreases as current_draw increases."""
        rewards = []
        for draw in [0.10, 0.40, 0.70, 1.00]:
            total, _ = compute_reward(_obs(current_draw=draw), ActionType.NO_ACTION, False)
            rewards.append(total)
        assert rewards[0] > rewards[-1], "Higher current draw must reduce reward"

    def test_energy_usage_proportional_to_current(self):
        """energy usage at 0.8 should be 4x the value at 0.2."""
        assert _compute_energy_usage(_obs(current_draw=0.80)) == pytest.approx(0.80, abs=1e-6)
        assert _compute_energy_usage(_obs(current_draw=0.20)) == pytest.approx(0.20, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. Action cost penalty
# ---------------------------------------------------------------------------

class TestActionCostPenalty:

    def test_action_cost_penalty_applied(self):
        """More expensive action must yield lower reward (same obs, no fault)."""
        obs = _nominal_obs()
        r_none,  _ = compute_reward(obs, ActionType.NO_ACTION,       False)
        r_reset, _ = compute_reward(obs, ActionType.SUBSYSTEM_RESET, False)
        assert r_none > r_reset, (
            f"NO_ACTION reward ({r_none:.4f}) must exceed SUBSYSTEM_RESET ({r_reset:.4f})"
        )

    def test_no_action_zero_cost(self):
        """_compute_action_cost for NO_ACTION must be 0.0."""
        assert _compute_action_cost(ActionType.NO_ACTION) == pytest.approx(0.0, abs=1e-9)

    def test_isolate_most_expensive(self):
        """ISOLATE_SUBSYSTEM must produce the highest action cost."""
        max_cost = max(_compute_action_cost(ActionType(i)) for i in range(8))
        isolate  = _compute_action_cost(ActionType.ISOLATE_SUBSYSTEM)
        assert isolate == pytest.approx(max_cost, abs=1e-9)

    def test_action_cost_in_unit_range(self):
        """All action costs must be in [0, 1]."""
        for i in range(8):
            val = _compute_action_cost(ActionType(i))
            assert 0.0 <= val <= 1.0, f"action {i} cost={val} out of [0,1]"

    def test_reward_penalty_scales_with_weight(self):
        """Action cost component in info must equal -W5 * cost."""
        obs = _nominal_obs()
        _, components = compute_reward(obs, ActionType.POWER_CYCLE, False)
        raw_cost = _compute_action_cost(ActionType.POWER_CYCLE)
        assert components["reward_action_cost"] == pytest.approx(-W5_ACTION_COST * raw_cost, abs=1e-6)


# ---------------------------------------------------------------------------
# 4. All 5 components returned in info
# ---------------------------------------------------------------------------

class TestRewardComponentsInInfo:

    def test_reward_components_returned_in_info(self):
        """compute_reward must return all 5 component keys."""
        total, components = compute_reward(_nominal_obs(), ActionType.NO_ACTION, False)
        required = {
            "reward_uptime", "reward_fault_severity", "reward_energy_usage",
            "reward_latency", "reward_action_cost", "reward_failure_penalty",
        }
        assert required == set(components.keys()), (
            f"Missing/extra keys: {set(components.keys())}"
        )

    def test_components_are_floats(self):
        """All component values must be float."""
        _, components = compute_reward(_nominal_obs(), ActionType.NO_ACTION, False)
        for k, v in components.items():
            assert isinstance(v, float), f"{k} must be float, got {type(v)}"

    def test_total_equals_component_sum_plus_penalty(self):
        """total must equal sum(components), which include the failure penalty."""
        for terminated in (False, True):
            total, components = compute_reward(_nominal_obs(), ActionType.NO_ACTION, terminated)
            expected = sum(components.values())
            assert components["reward_failure_penalty"] == (FAILURE_PENALTY if terminated else 0.0)
            assert total == pytest.approx(expected, abs=1e-6), (
                f"terminated={terminated}: total={total:.4f} != sum={expected:.4f}"
            )

    def test_gym_env_step_info_has_v2_components(self):
        """StratosGymEnv step info must include all 5 v2 component keys."""
        env = StratosGymEnv(track="privileged", reward_version="v2")
        env.reset()
        _, _, terminated, _, info = env.step(0)
        required = {
            "reward_uptime", "reward_fault_severity", "reward_energy_usage",
            "reward_latency", "reward_action_cost", "reward_version",
        }
        for k in required:
            assert k in info, f"Missing key in step info: {k}"
        assert info["reward_version"] == "v2"


# ---------------------------------------------------------------------------
# 5. Reward range stays stable
# ---------------------------------------------------------------------------

# Derived from the weights. The literals used before (-3.5, +1, -40) matched
# V2 weights that were changed on purpose without updating this test.
_MIN_STEP_REWARD = -sum(w for k, w in WEIGHTS.items() if k != "w1_uptime")


class TestRewardRange:

    def test_reward_range_stays_stable(self):
        """Non-terminal reward must stay within the range its weights allow."""
        test_cases = [
            _nominal_obs(),
            _obs(seu_flag=1.0, latchup_flag=1.0, thermal_fault_flag=1.0,
                 memory_fault_flag=1.0, power_fault_flag=1.0,
                 cpu_temperature=0.95, power_temperature=0.90, current_draw=1.0),
        ]
        for obs in test_cases:
            for action in range(8):
                total, _ = compute_reward(obs, ActionType(action), False)
                assert _MIN_STEP_REWARD <= total <= MAX_REWARD_PER_STEP, (
                    f"Reward {total:.4f} out of range for action={action}"
                )

    def test_terminal_reward_is_strongly_negative(self):
        """On failure, reward must be well below 0."""
        total, _ = compute_reward(_nominal_obs(), ActionType.NO_ACTION, terminated=True)
        assert total <= FAILURE_PENALTY + MAX_REWARD_PER_STEP, f"Terminal reward should be << 0: {total:.4f}"

    def test_best_reward_at_nominal_no_action(self):
        """Best achievable reward: nominal state, NO_ACTION, no failure."""
        total, _ = compute_reward(_nominal_obs(), ActionType.NO_ACTION, False)
        # uptime=1 (=W1), all penalties minimal
        assert total > 0.5, f"Nominal no-action reward should be positive: {total:.4f}"

    def test_gym_reward_within_range(self):
        """Over 100 gym steps, rewards must stay in range, failure included."""
        env = StratosGymEnv(track="privileged", reward_version="v2")
        env.reset()
        for _ in range(100):
            _, reward, terminated, _, _ = env.step(0)
            assert FAILURE_PENALTY + _MIN_STEP_REWARD <= reward <= MAX_REWARD_PER_STEP, f"reward {reward:.4f} out of range"
            if terminated:
                env.reset()


# ---------------------------------------------------------------------------
# 6. Fault severity scaling
# ---------------------------------------------------------------------------

class TestFaultSeverity:

    def test_fault_severity_increases_with_more_flags(self):
        """More active flags must yield higher fault_severity score."""
        s0 = _compute_fault_severity(_obs(seu_flag=0.0))
        s1 = _compute_fault_severity(_obs(seu_flag=1.0))
        s3 = _compute_fault_severity(_obs(seu_flag=1.0, latchup_flag=1.0, thermal_fault_flag=1.0))
        assert s0 < s1 < s3, f"Severity must increase with flags: {s0:.3f} < {s1:.3f} < {s3:.3f}"

    def test_fault_severity_in_unit_range(self):
        """_compute_fault_severity must always be in [0, 1]."""
        all_flags = _obs(seu_flag=1.0, latchup_flag=1.0,
                         thermal_fault_flag=1.0, memory_fault_flag=1.0, power_fault_flag=1.0,
                         cpu_temperature=1.0, power_temperature=1.0)
        assert 0.0 <= _compute_fault_severity(all_flags) <= 1.0

    def test_high_temp_increases_severity(self):
        """Higher cpu_temperature must increase fault severity."""
        s_low  = _compute_fault_severity(_obs(cpu_temperature=0.30))
        s_high = _compute_fault_severity(_obs(cpu_temperature=0.95))
        assert s_high > s_low


# ---------------------------------------------------------------------------
# 7. Recovery latency component
# ---------------------------------------------------------------------------

class TestRecoveryLatency:

    def test_nominal_state_has_zero_latency(self):
        """At exactly nominal values, recovery_latency must be 0."""
        obs = _obs(
            cpu_temperature=_NOMINAL_CPU_TEMP,
            power_temperature=_NOMINAL_PWR_TEMP,
            battery_soc=_NOMINAL_BATTERY_SOC,
        )
        assert _compute_recovery_latency(obs) == pytest.approx(0.0, abs=1e-9)

    def test_latency_increases_with_deviation(self):
        """Recovery latency must increase as cpu_temperature deviates from nominal."""
        lo = _compute_recovery_latency(_obs(cpu_temperature=0.40))
        hi = _compute_recovery_latency(_obs(cpu_temperature=0.85))
        assert hi > lo

    def test_latency_in_unit_range(self):
        """Recovery latency must stay in [0, 1]."""
        worst = _obs(cpu_temperature=1.0, power_temperature=1.0, battery_soc=0.0)
        val = _compute_recovery_latency(worst)
        assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# 8. v1/v2 switching
# ---------------------------------------------------------------------------

class TestRewardVersionSwitching:

    def test_v2_is_default(self):
        """StratosGymEnv default reward_version must be v2."""
        env = StratosGymEnv(track="privileged")
        assert env._reward_version == "v2"

    def test_v1_backward_compat(self):
        """StratosGymEnv(reward_version='v1') must still return v1 components."""
        env = StratosGymEnv(track="privileged", reward_version="v1")
        env.reset()
        _, _, _, _, info = env.step(0)
        assert info["reward_version"] == "v1"
        assert "reward_survival" in info, "v1 must return reward_survival"

    def test_v2_info_has_different_keys_than_v1(self):
        """v2 info keys must differ from v1 info keys."""
        env_v1 = StratosGymEnv(track="privileged", reward_version="v1")
        env_v2 = StratosGymEnv(track="privileged", reward_version="v2")
        env_v1.reset(); env_v2.reset()
        _, _, _, _, info_v1 = env_v1.step(0)
        _, _, _, _, info_v2 = env_v2.step(0)
        assert "reward_uptime" in info_v2 and "reward_uptime" not in info_v1

    def test_weights_dict_exported(self):
        """WEIGHTS constant must be a dict with all 5 weight keys."""
        from stratos.rewards.reward_v2 import WEIGHTS
        expected = {"w1_uptime", "w2_fault_severity", "w3_energy_usage",
                    "w4_recovery_latency", "w5_action_cost"}
        assert expected == set(WEIGHTS.keys())


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
