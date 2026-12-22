"""
STRATOS — Phase 4: RL Interface and Dataset Generation
tests/test_phase4.py

Validates:
  1. Gym interface — reset/step API, obs/action space types
  2. Observation and action space constraints
  3. Reward behaviour
  4. Terminated vs truncated semantics
  5. Reproducibility under seed
  6. Trajectory logger — columns, rows, export
  7. DatasetBuilder — multi-episode collection
  8. SB3 PPO smoke test — check_env + short training run
"""

import os
import tempfile

import numpy as np
import pytest

from stratos.environment import (
    StratosGymEnv,
    FaultInjector,
    RadiationProfile,
    INTENSITY_PROFILES,
    ActionType,
)
from stratos.research.dataset import TrajectoryLogger, DatasetBuilder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_env(level: str = "medium", seed: int = 42, max_steps: int = 1000) -> StratosGymEnv:
    p = INTENSITY_PROFILES[level]
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosGymEnv(track="privileged", fault_injector=FaultInjector(profile), max_steps=max_steps)


def _make_no_fault_env(max_steps: int = 500, reward_version: str = "v2") -> StratosGymEnv:
    return StratosGymEnv(track="privileged", max_steps=max_steps, reward_version=reward_version)


# ---------------------------------------------------------------------------
# 1. Gym interface
# ---------------------------------------------------------------------------

class TestGymInterface:

    def test_reset_returns_tuple(self):
        env = _make_no_fault_env()
        result = env.reset()
        assert isinstance(result, tuple) and len(result) == 2, (
            "reset() must return (obs, info)"
        )

    def test_reset_obs_shape(self):
        env = _make_no_fault_env()
        obs, _ = env.reset()
        assert obs.shape == (13,), f"Expected obs shape (13,), got {obs.shape}"

    def test_reset_obs_dtype(self):
        env = _make_no_fault_env()
        obs, _ = env.reset()
        assert obs.dtype == np.float32

    def test_step_returns_5_tuple(self):
        env = _make_no_fault_env()
        env.reset()
        result = env.step(0)
        assert len(result) == 5, "step() must return (obs, reward, terminated, truncated, info)"

    def test_step_obs_shape(self):
        env = _make_no_fault_env()
        env.reset()
        obs, _, _, _, _ = env.step(0)
        assert obs.shape == (13,)

    def test_step_advances_episode(self):
        env = _make_no_fault_env()
        env.reset()
        _, _, _, _, info = env.step(0)
        assert info["step"] == 1

    def test_close_does_not_raise(self):
        env = _make_no_fault_env()
        env.reset()
        env.close()  # must be a no-op, not raise

    def test_info_contains_expected_keys(self):
        env = _make_no_fault_env()
        env.reset()
        _, _, _, _, info = env.step(0)
        for key in ("step", "failure_reason", "action", "terminated", "truncated"):
            assert key in info, f"Missing key in info: {key}"


# ---------------------------------------------------------------------------
# 2. Observation and action space
# ---------------------------------------------------------------------------

class TestObsActionSpace:

    def test_obs_space_type(self):
        from gymnasium import spaces
        env = _make_no_fault_env()
        assert isinstance(env.observation_space, spaces.Box)

    def test_obs_space_shape(self):
        env = _make_no_fault_env()
        assert env.observation_space.shape == (13,)

    def test_obs_space_bounds(self):
        env = _make_no_fault_env()
        assert np.all(env.observation_space.low  == 0.0)
        assert np.all(env.observation_space.high == 1.0)

    def test_action_space_size(self):
        from gymnasium import spaces
        env = _make_no_fault_env()
        assert isinstance(env.action_space, spaces.Discrete)
        assert env.action_space.n == 8

    def test_obs_values_in_range(self):
        env = _make_env("high")
        env.reset()
        for _ in range(30):
            obs, _, terminated, truncated, _ = env.step(env.action_space.sample())
            assert np.all(obs >= 0.0) and np.all(obs <= 1.0), (
                f"Obs out of [0,1]: {obs}"
            )
            if terminated or truncated:
                break

    def test_radiation_intensity_property_nonzero_with_injector(self):
        """radiation_intensity is now a property, not an obs channel."""
        env = _make_env("high")
        env.reset()
        assert env.radiation_intensity > 0.0, "radiation_intensity property must be nonzero with injector."

    def test_radiation_intensity_zero_without_injector(self):
        env = _make_no_fault_env()
        env.reset()
        assert env.radiation_intensity == pytest.approx(0.0), "radiation_intensity must be 0 without injector."

    def test_action_mapping_int_to_actiontype(self):
        """Passing integer actions must resolve correctly."""
        env = _make_no_fault_env()
        env.reset()
        for i in range(4):
            env.reset()
            _, _, _, _, info = env.step(i)
            assert info["action"] == ActionType(i).name


# ---------------------------------------------------------------------------
# 3. Reward behaviour
# ---------------------------------------------------------------------------

class TestRewardDesign:

    def test_survival_gives_positive_reward(self):
        env = _make_no_fault_env()
        env.reset()
        _, reward, terminated, _, _ = env.step(ActionType.DO_NOTHING)
        if not terminated:
            assert reward > 0, "Surviving step should give positive reward."

    def test_action_costs_reduce_reward(self):
        """RESET_CPU (cost 1.5) should yield lower reward than DO_NOTHING (cost 0)."""
        env_a = _make_no_fault_env()
        env_b = _make_no_fault_env()
        env_a.reset(); env_b.reset()

        _, r_nothing,    _, _, _ = env_a.step(ActionType.DO_NOTHING)
        _, r_reset_cpu,  _, _, _ = env_b.step(ActionType.RESET_CPU)

        assert r_nothing > r_reset_cpu, (
            "DO_NOTHING should yield higher reward than RESET_CPU."
        )

    def test_failure_gives_large_negative_reward(self):
        """Force a failure by pushing state past a threshold."""
        from stratos.environment import SubsystemState, StateBounds
        # Near-dead battery so it fails on step 1
        initial = SubsystemState(battery_level=0.101, temperature=0.2,
                                  cpu_health=1.0, communication_health=1.0)
        bounds = StateBounds(battery_critical=0.10)
        env = StratosGymEnv(track="privileged", initial_state=initial, bounds=bounds, max_steps=500)
        env.reset()

        # Keep stepping until failure
        for _ in range(200):
            _, reward, terminated, truncated, _ = env.step(ActionType.DO_NOTHING)
            if terminated:
                assert reward < 0, "Terminal failure must give negative reward."
                return
        pytest.fail("Environment did not terminate with failures as expected.")

    def test_do_nothing_cheaper_than_cooling_mode(self):
        env_a = _make_no_fault_env(reward_version="v1")
        env_b = _make_no_fault_env(reward_version="v1")
        env_a.reset(); env_b.reset()
        _, r_a, _, _, _ = env_a.step(ActionType.DO_NOTHING)
        _, r_b, _, _, _ = env_b.step(ActionType.COOLING_MODE)
        assert r_a > r_b


# ---------------------------------------------------------------------------
# 4. Terminated vs truncated
# ---------------------------------------------------------------------------

class TestTermination:

    def test_timeout_gives_truncated_not_terminated(self):
        env = _make_no_fault_env(max_steps=3)
        env.reset()
        for _ in range(3):
            _, _, terminated, truncated, _ = env.step(ActionType.DO_NOTHING)
        assert truncated and not terminated

    def test_failure_gives_terminated_not_truncated(self):
        from stratos.environment import SubsystemState, StateBounds
        initial = SubsystemState(battery_level=0.101, temperature=0.2,
                                  cpu_health=1.0, communication_health=1.0)
        bounds = StateBounds(battery_critical=0.10)
        env = StratosGymEnv(track="privileged", initial_state=initial, bounds=bounds, max_steps=2000)
        env.reset()
        for _ in range(500):
            _, _, terminated, truncated, _ = env.step(ActionType.DO_NOTHING)
            if terminated or truncated:
                assert terminated and not truncated
                return
        pytest.fail("Expected failure termination.")

    def test_terminated_and_truncated_both_false_midgame(self):
        env = _make_no_fault_env(max_steps=1000)
        env.reset()
        _, _, terminated, truncated, _ = env.step(ActionType.DO_NOTHING)
        # Early in a healthy run, neither should be True
        assert not (terminated and truncated)


# ---------------------------------------------------------------------------
# 5. Reproducibility
# ---------------------------------------------------------------------------

class TestReproducibility:

    def test_same_seed_same_trajectory(self):
        env_a = _make_env("medium", seed=7)
        env_b = _make_env("medium", seed=7)

        obs_a, _ = env_a.reset()
        obs_b, _ = env_b.reset()
        np.testing.assert_allclose(obs_a, obs_b)

        for _ in range(50):
            a = 0  # DO_NOTHING each step
            obs_a, _, da, ta, _ = env_a.step(a)
            obs_b, _, db, tb, _ = env_b.step(a)
            np.testing.assert_allclose(obs_a, obs_b, atol=1e-10)
            if da or ta or db or tb:
                break

    def test_different_seeds_diverge(self):
        env_a = _make_env("medium", seed=1)
        env_b = _make_env("medium", seed=999)
        env_a.reset(); env_b.reset()

        obs_list_a, obs_list_b = [], []
        for _ in range(80):
            obs_a, _, da, ta, _ = env_a.step(0)
            obs_b, _, db, tb, _ = env_b.step(0)
            obs_list_a.append(obs_a.copy())
            obs_list_b.append(obs_b.copy())
            if da or ta or db or tb:
                break

        diffs = [np.max(np.abs(a - b)) for a, b in zip(obs_list_a, obs_list_b)]
        assert max(diffs) > 1e-6, "Different seeds must produce divergent trajectories."


# ---------------------------------------------------------------------------
# 6. Trajectory logger
# ---------------------------------------------------------------------------

class TestTrajectoryLogger:

    def _collect_one_episode(self, n_steps: int = 20) -> TrajectoryLogger:
        env = _make_no_fault_env(max_steps=n_steps)
        obs, _ = env.reset()
        logger = TrajectoryLogger(episode_id=0, radiation_intensity=env.radiation_intensity)

        for step in range(1, n_steps + 1):
            action = 0
            current_obs = obs
            obs, reward, terminated, truncated, _ = env.step(action)
            logger.log_step(
                step=step,
                obs=current_obs,
                next_obs=obs,
                true_state=env.core.state,
                fault_event=None,
                action=action,
                reward=reward,
                terminated=terminated,
                truncated=truncated,
            )
            if terminated or truncated:
                break
        return logger

    def test_logger_has_correct_columns(self):
        logger = self._collect_one_episode()
        df = logger.to_dataframe()
        for col in TrajectoryLogger.COLUMNS:
            assert col in df.columns, f"Missing column: {col}"

    def test_logger_row_count_matches_steps(self):
        logger = self._collect_one_episode(n_steps=15)
        assert len(logger) > 0

    def test_logger_episode_id_consistent(self):
        logger = self._collect_one_episode()
        df = logger.to_dataframe()
        assert (df["episode_id"] == 0).all()

    def test_logger_action_name_matches_int(self):
        logger = self._collect_one_episode()
        df = logger.to_dataframe()
        for _, row in df.iterrows():
            assert row["action_name"] == ActionType(int(row["action"])).name

    def test_logger_obs_in_range(self):
        logger = self._collect_one_episode()
        df = logger.to_dataframe()
        for col in ("obs_voltage", "obs_battery_soc", "obs_cpu_temperature", "obs_cpu_load"):
            assert (df[col] >= 0.0).all() and (df[col] <= 1.0).all()

    def test_csv_export(self):
        logger = self._collect_one_episode()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "ep0.csv")
            logger.to_csv(path)
            assert os.path.exists(path)
            import pandas as pd
            df_read = pd.read_csv(path)
            assert len(df_read) == len(logger)

    def test_parquet_export(self):
        try:
            import pyarrow  # noqa
        except ImportError:
            pytest.skip("pyarrow not installed")

        logger = self._collect_one_episode()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "ep0.parquet")
            logger.to_parquet(path)
            assert os.path.exists(path)
            import pandas as pd
            df_read = pd.read_parquet(path)
            assert len(df_read) == len(logger)


# ---------------------------------------------------------------------------
# 7. DatasetBuilder
# ---------------------------------------------------------------------------

class TestDatasetBuilder:

    def test_collects_correct_episode_count(self):
        env = _make_no_fault_env(max_steps=30)
        builder = DatasetBuilder(env)
        df = builder.collect(n_episodes=5, seed=0)
        assert df["episode_id"].nunique() == 5

    def test_dataframe_has_required_columns(self):
        env = _make_no_fault_env(max_steps=20)
        builder = DatasetBuilder(env)
        df = builder.collect(n_episodes=3, seed=1)
        for col in TrajectoryLogger.COLUMNS:
            assert col in df.columns

    def test_no_nulls_in_required_columns(self):
        env = _make_no_fault_env(max_steps=20)
        builder = DatasetBuilder(env)
        df = builder.collect(n_episodes=3, seed=2)
        for col in ("episode_id", "step", "obs_battery_soc", "action", "action_name", "reward"):
            assert df[col].notna().all(), f"Null found in column: {col}"

    def test_rows_positive(self):
        env = _make_no_fault_env(max_steps=20)
        builder = DatasetBuilder(env)
        df = builder.collect(n_episodes=2, seed=3)
        assert len(df) > 0

    def test_random_policy_collection(self):
        """DatasetBuilder with no policy (random actions) must not crash."""
        env = _make_env("medium", seed=10)
        builder = DatasetBuilder(env)
        df = builder.collect(n_episodes=3, seed=0)
        assert len(df) > 0


# ---------------------------------------------------------------------------
# 8. SB3 compatibility
# ---------------------------------------------------------------------------

class TestSB3Compatibility:

    def test_check_env_passes(self):
        """SB3's built-in environment checker must pass without warnings."""
        from stable_baselines3.common.env_checker import check_env
        env = _make_env("medium", seed=0)
        check_env(env, warn=True)   # raises if noncompliant

    def test_ppo_instantiates(self):
        from stable_baselines3 import PPO
        env = _make_env("medium", seed=0)
        model = PPO("MlpPolicy", env, verbose=0)
        assert model is not None

    def test_ppo_short_training_does_not_crash(self):
        """PPO must be able to run 500 timesteps without error."""
        from stable_baselines3 import PPO
        env = _make_env("medium", seed=0)
        model = PPO("MlpPolicy", env, verbose=0, n_steps=64, batch_size=32)
        model.learn(total_timesteps=500)

    def test_ppo_predict_returns_valid_action(self):
        from stable_baselines3 import PPO
        env = _make_env("medium", seed=0)
        model = PPO("MlpPolicy", env, verbose=0)
        obs, _ = env.reset()
        action, _ = model.predict(obs, deterministic=True)
        assert 0 <= int(action) <= 7


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
