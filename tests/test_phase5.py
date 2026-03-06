"""
STRATOS — Phase 5: 13D Observation Space Tests
tests/test_phase5.py

Validates:
  1. Observation vector length == 13
  2. All state variables remain in [0, 1]
  3. recent_fault_count computation (circular buffer)
  4. Environment reset initializes all 13 variables correctly
  5. Fault flags appear in observations
  6. Gym observation space updated to Box(13,)
  7. TrajectoryLogger columns include all 13 obs_* keys
"""

import collections

import numpy as np
import pytest

from stratos.environment import (
    StratosGymEnv,
    StratosEnv,
    FaultInjector,
    INTENSITY_PROFILES,
    RadiationProfile,
    SubsystemState,
    StateBounds,
)
from stratos.environment.stratos_env import OBS_KEYS, OBS_DIM
from stratos.environment.fault_injection import FaultType
from stratos.dataset.trajectory_logger import TrajectoryLogger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_gym_env(profile_name: str = "medium", seed: int = 42,
                  max_steps: int = 200) -> StratosGymEnv:
    p = INTENSITY_PROFILES[profile_name]
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosGymEnv(
        fault_injector=FaultInjector(profile),
        max_steps=max_steps,
        seed=seed,
    )


def _make_core_env(seed: int = 42) -> StratosEnv:
    p = INTENSITY_PROFILES["medium"]
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosEnv(fault_injector=FaultInjector(profile), max_steps=500, seed=seed)


# ---------------------------------------------------------------------------
# 1. Observation shape
# ---------------------------------------------------------------------------

class TestObservationShape:

    def test_obs_dim_constant_is_13(self):
        assert OBS_DIM == 13

    def test_obs_keys_length_is_13(self):
        assert len(OBS_KEYS) == 13

    def test_reset_obs_length(self):
        env = _make_gym_env()
        obs, _ = env.reset()
        assert obs.shape == (13,), f"Expected (13,), got {obs.shape}"

    def test_step_obs_length(self):
        env = _make_gym_env()
        obs, _ = env.reset()
        obs, _, _, _, _ = env.step(0)
        assert obs.shape == (13,), f"Expected (13,), got {obs.shape}"

    def test_core_reset_obs_keys(self):
        env = _make_core_env()
        obs_dict = env.reset()
        # obs dict contains 13 OBS_KEYS plus legacy Phase1 aliases — check superset
        assert set(OBS_KEYS).issubset(obs_dict.keys()), \
            f"Missing OBS_KEYS: {set(OBS_KEYS) - set(obs_dict.keys())}"

    def test_obs_dtype_float32(self):
        env = _make_gym_env()
        obs, _ = env.reset()
        assert obs.dtype == np.float32


# ---------------------------------------------------------------------------
# 2. All state variables in [0, 1]
# ---------------------------------------------------------------------------

class TestStateBounds:

    def test_reset_obs_in_unit_range(self):
        env = _make_gym_env()
        obs, _ = env.reset()
        assert np.all(obs >= 0.0), f"Obs has negative values: {obs}"
        assert np.all(obs <= 1.0), f"Obs exceeds 1.0: {obs}"

    def test_step_obs_always_in_unit_range(self):
        env = _make_gym_env(seed=7, max_steps=100)
        obs, _ = env.reset()
        for _ in range(100):
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            assert np.all(obs >= 0.0), f"Obs below 0: {obs}"
            assert np.all(obs <= 1.0), f"Obs above 1: {obs}"
            if terminated or truncated:
                break

    def test_initial_state_fields_in_range(self):
        state = SubsystemState()
        for k, v in state.as_dict().items():
            assert 0.0 <= v <= 1.0, f"Field {k}={v} out of [0,1]"

    def test_clamp_all_preserves_range(self):
        # Create a deliberately out-of-range state and clamp it
        state = SubsystemState(
            battery_level=1.5, temperature=-0.1, cpu_health=2.0,
            communication_health=-0.5, voltage=1.2, memory_integrity=-0.3,
        )
        clamped = state.clamp_all()
        for k, v in clamped.as_dict().items():
            assert 0.0 <= v <= 1.0, f"After clamp_all: {k}={v} out of [0,1]"


# ---------------------------------------------------------------------------
# 3. Recent fault count computation
# ---------------------------------------------------------------------------

class TestRecentFaultCount:

    def test_no_faults_gives_zero(self):
        # Deterministic env without injector → no faults
        env = StratosEnv(max_steps=50, seed=0)  # no fault_injector
        env.reset()
        for _ in range(30):
            obs, done, _ = env.step(0)
            if done:
                break
        assert env.state.recent_fault_count == pytest.approx(0.0)

    def test_recent_fault_count_range(self):
        """recent_fault_count must stay in [0, 1] even under high radiation."""
        env = _make_core_env(seed=99)
        env.reset()
        for _ in range(50):
            obs, done, _ = env.step(0)
            rfc = obs.get("recent_fault_count", env.state.recent_fault_count)
            assert 0.0 <= rfc <= 1.0, f"recent_fault_count={rfc} out of range"
            if done:
                break

    def test_fault_count_increments_with_faults(self):
        """After steps with faults, recent_fault_count should accumulate."""
        env = _make_core_env(seed=42)
        env.reset()
        # Run steps and track whether any faults happened in the last 10
        for _ in range(20):
            obs, done, _ = env.step(0)
            if done:
                break
        # Track faults in last 10 steps of fault_log
        fault_log = env.fault_log
        if len(fault_log) > 0:
            # At least one fault occurred — recent_fault_count should reflect buffer
            # Check output of the most recent obs dict directly
            recent = env.state.recent_fault_count
            # Count from fault_log how many occurred in last step_count - 10 to step_count
            steps_in_window = [e for e in fault_log if e["step"] > max(0, env.step_count - 10)]
            expected = len(steps_in_window) / 10.0
            assert recent == pytest.approx(expected, abs=0.02)

    def test_fault_count_is_faults_over_10(self):
        """Verify recent_fault_count = faults_in_last_10_steps / 10."""
        env = _make_core_env(seed=1)
        env.reset()
        # Run at least 10 steps
        for _ in range(15):
            _, done, _ = env.step(0)
            if done:
                break
        # Compare against direct count from fault_log
        step_now = env.step_count
        recent_from_log = [e for e in env.fault_log
                           if e["step"] > max(0, step_now - 10)]
        expected = len(recent_from_log) / 10.0
        # recent_fault_count from state should match
        actual = env.state.recent_fault_count
        assert actual == pytest.approx(expected, abs=0.02)


# ---------------------------------------------------------------------------
# 4. Reset initializes all 13 variables
# ---------------------------------------------------------------------------

class TestResetInitialization:

    def test_reset_returns_obs_dict_with_all_keys(self):
        env = _make_core_env()
        obs = env.reset()
        for key in OBS_KEYS:
            assert key in obs, f"Key {key!r} missing from reset obs"

    def test_reset_fault_flags_are_zero(self):
        env = _make_core_env()
        env.reset()
        s = env.state
        assert s.seu_flag == 0
        assert s.latchup_flag == 0
        assert s.thermal_fault_flag == 0
        assert s.memory_fault_flag == 0
        assert s.power_fault_flag == 0

    def test_reset_recent_fault_count_is_zero(self):
        env = _make_core_env()
        env.reset()
        assert env.state.recent_fault_count == pytest.approx(0.0)

    def test_double_reset_clears_fault_buffer(self):
        env = _make_core_env()
        env.reset()
        for _ in range(20):
            _, done, _ = env.step(0)
            if done:
                break
        # Second reset
        env.reset()
        assert env.state.recent_fault_count == pytest.approx(0.0)

    def test_nominal_initial_values(self):
        state = SubsystemState()
        assert state.voltage == pytest.approx(0.85)
        assert state.current_draw == pytest.approx(0.40)
        assert state.battery_soc == pytest.approx(0.90)
        assert state.cpu_temperature == pytest.approx(0.30)
        assert state.power_temperature == pytest.approx(0.25)
        assert state.memory_integrity == pytest.approx(1.00)
        assert state.cpu_load == pytest.approx(0.30)


# ---------------------------------------------------------------------------
# 5. Fault flags in observations
# ---------------------------------------------------------------------------

class TestFaultFlags:

    def test_seu_flag_is_zero_or_one(self):
        env = _make_core_env(seed=5)
        env.reset()
        for _ in range(50):
            obs, done, _ = env.step(0)
            assert obs["seu_flag"] in (0.0, 1.0), f"seu_flag={obs['seu_flag']} not 0 or 1"
            if done:
                break

    def test_latchup_flag_is_zero_or_one(self):
        env = _make_core_env(seed=5)
        env.reset()
        for _ in range(50):
            obs, done, _ = env.step(0)
            assert obs["latchup_flag"] in (0.0, 1.0)
            if done:
                break

    def test_flags_are_floats_in_obs(self):
        """Flags are returned as float in the obs dict for gym array compatibility."""
        env = _make_core_env(seed=3)
        obs = env.reset()
        for flag_key in ("seu_flag", "latchup_flag", "thermal_fault_flag",
                         "memory_fault_flag", "power_fault_flag"):
            assert isinstance(obs[flag_key], float), \
                f"{flag_key} should be float in obs dict, got {type(obs[flag_key])}"

    def test_gym_obs_flags_in_expected_positions(self):
        """Verify flag channels are at the correct ndarray indices."""
        env = _make_gym_env()
        obs, _ = env.reset()
        # At reset, all flags should be 0.0
        for i, key in enumerate(OBS_KEYS):
            if "flag" in key:
                assert obs[i] == pytest.approx(0.0), \
                    f"Flag {key} at index {i} should be 0.0 at reset, got {obs[i]}"

    def test_thermal_flag_set_on_high_temperature(self):
        """Force a near-threshold temperature and verify thermal_fault_flag fires."""
        bounds = StateBounds(temperature_max=0.30)  # very low threshold
        initial = SubsystemState(temperature=0.35)  # above threshold
        env = StratosEnv(initial_state=initial, bounds=bounds, max_steps=5, seed=0)
        env.reset()
        obs, _, _ = env.step(0)
        # temperature starts at 0.35 which is > 0.30, so thermal_fault_flag should be 1
        assert obs.get("thermal_fault_flag", 0.0) == pytest.approx(1.0), \
            f"thermal_fault_flag should be 1 when temp > threshold, got {obs.get('thermal_fault_flag')}"


# ---------------------------------------------------------------------------
# 6. Gym observation space
# ---------------------------------------------------------------------------

class TestGymObsSpace:

    def test_observation_space_shape(self):
        env = _make_gym_env()
        assert env.observation_space.shape == (13,)

    def test_observation_space_bounds(self):
        env = _make_gym_env()
        assert env.observation_space.low.min() == pytest.approx(0.0)
        assert env.observation_space.high.max() == pytest.approx(1.0)

    def test_reset_obs_within_observation_space(self):
        env = _make_gym_env()
        obs, _ = env.reset()
        assert env.observation_space.contains(obs), \
            f"Reset obs not within observation_space: {obs}"


# ---------------------------------------------------------------------------
# 7. TrajectoryLogger columns
# ---------------------------------------------------------------------------

class TestLoggerColumns:

    def test_columns_contain_all_obs_keys(self):
        expected_obs_cols = {f"obs_{k}" for k in OBS_KEYS}
        actual_cols = set(TrajectoryLogger.COLUMNS)
        missing = expected_obs_cols - actual_cols
        assert not missing, f"TrajectoryLogger.COLUMNS missing: {missing}"

    def test_columns_count(self):
        # episode_id, step = 2
        # 13 obs_* channels
        # true_battery, true_temperature, true_cpu, true_comms = 4
        # fault_type = 1
        # action, action_name, reward, terminated, truncated = 5
        # Total = 2 + 13 + 4 + 1 + 5 = 25
        assert len(TrajectoryLogger.COLUMNS) == 25

    def test_log_step_produces_correct_columns(self):
        logger = TrajectoryLogger(episode_id=0)
        obs = np.zeros(13, dtype=np.float32)
        state = SubsystemState()
        logger.log_step(
            step=1, obs=obs, true_state=state,
            fault_event=None, action=0,
            reward=1.0, terminated=False, truncated=False,
        )
        df = logger.to_dataframe()
        assert list(df.columns) == TrajectoryLogger.COLUMNS
        assert len(df) == 1

    def test_obs_values_stored_correctly(self):
        logger = TrajectoryLogger(episode_id=0)
        obs = np.arange(13, dtype=np.float32) / 13.0
        state = SubsystemState()
        logger.log_step(
            step=1, obs=obs, true_state=state,
            fault_event=None, action=0,
            reward=1.0, terminated=False, truncated=False,
        )
        df = logger.to_dataframe()
        for i, key in enumerate(OBS_KEYS):
            col = f"obs_{key}"
            assert df[col].iloc[0] == pytest.approx(float(obs[i]), abs=1e-6), \
                f"Column {col}: expected {obs[i]}, got {df[col].iloc[0]}"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
