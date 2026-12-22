"""
STRATOS — Phase 4.2: Experiment Runner and Baseline Policies Tests
tests/test_phase4_2.py

Validates:
  1. Baseline policies          — correct return types and expected behaviours
  2. Metrics computation        — correct formula against known data
  3. ExperimentRunner.run()     — correct folder layout and all files created
  4. EvaluationSummary          — save/load round-trip, all fields present
  5. run_comparison()           — multiple policies, comparison.json
  6. All Phase 1–4.1 tests unaffected (implicit via full suite run)
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from stratos.environment import (
    StratosGymEnv,
    FaultInjector,
    INTENSITY_PROFILES,
    RadiationProfile,
    ActionType,
)
from stratos.research.policies import (
    no_action_policy,
    random_policy,
    make_random_policy,
    heuristic_policy,
    telemetry_heuristic_policy,
    BASELINE_POLICIES,
)
from stratos.research.experiments import ExperimentRunner, EvaluationSummary, compute_metrics
from stratos.research.dataset import DatasetBuilder


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _medium_env(seed: int = 42, max_steps: int = 100) -> StratosGymEnv:
    p = INTENSITY_PROFILES["medium"]
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosGymEnv(track="privileged", fault_injector=FaultInjector(profile), max_steps=max_steps)


def _simple_obs(
    battery=0.8, temp=0.4, cpu=0.8, comms=0.9, rad=0.0
) -> np.ndarray:
    """
    Build a 13-element obs array (Phase 5 layout) from legacy args.

    Mapping:
        temp  -> obs[3] cpu_temperature
        cpu   -> obs[6] cpu_load  (was cpu_health)
    All other channels filled with nominal safe values.
    """
    obs = np.array([
        0.85,   # [0]  voltage
        0.40,   # [1]  current_draw
        battery,# [2]  battery_soc  (proxy for battery)
        temp,   # [3]  cpu_temperature  (proxy for temperature)
        0.25,   # [4]  power_temperature
        0.95,   # [5]  memory_integrity
        cpu,    # [6]  cpu_load  (proxy for cpu_health)
        0.0,    # [7]  seu_flag
        0.0,    # [8]  latchup_flag
        0.0,    # [9]  thermal_fault_flag
        0.0,    # [10] memory_fault_flag
        0.0,    # [11] power_fault_flag
        0.0,    # [12] recent_fault_count
    ], dtype=np.float32)
    return obs


def _collect_small(env: StratosGymEnv, policy, n: int = 5) -> pd.DataFrame:
    builder = DatasetBuilder(env)
    return builder.collect(n_episodes=n, seed=0, policy=policy)


# ---------------------------------------------------------------------------
# 1. Baseline policies
# ---------------------------------------------------------------------------

class TestBaselinePolicies:

    def test_no_action_always_returns_zero(self):
        for _ in range(20):
            obs = np.random.rand(13).astype(np.float32)
            assert no_action_policy(obs) == 0

    def test_random_policy_returns_valid_action(self):
        obs = _simple_obs()
        for _ in range(50):
            action = random_policy(obs)
            assert 0 <= action <= 7   # 8 actions: NO_ACTION … DIAGNOSE

    def test_make_random_policy_is_reproducible(self):
        p1 = make_random_policy(seed=7)
        p2 = make_random_policy(seed=7)
        obs = _simple_obs()
        actions_1 = [p1(obs) for _ in range(30)]
        actions_2 = [p2(obs) for _ in range(30)]
        assert actions_1 == actions_2

    def test_make_random_policy_different_seeds_differ(self):
        p1 = make_random_policy(seed=1)
        p2 = make_random_policy(seed=9999)
        obs = _simple_obs()
        actions_1 = [p1(obs) for _ in range(30)]
        actions_2 = [p2(obs) for _ in range(30)]
        assert actions_1 != actions_2

    def test_heuristic_cooling_on_hot_temp(self):
        obs = _simple_obs(temp=0.80)
        assert heuristic_policy(obs) == ActionType.COOLING_MODE

    def test_heuristic_reset_on_low_cpu(self):
        obs = _simple_obs(temp=0.40, cpu=0.15)   # cpu_load < 0.20 threshold → RESET_CPU
        assert heuristic_policy(obs) == ActionType.RESET_CPU

    def test_heuristic_reduce_load_on_warm_temp(self):
        obs = _simple_obs(temp=0.60, cpu=0.80)
        assert heuristic_policy(obs) == ActionType.REDUCE_LOAD

    def test_heuristic_do_nothing_nominal(self):
        obs = _simple_obs(temp=0.30, cpu=0.90)
        assert heuristic_policy(obs) == ActionType.DO_NOTHING

    def test_heuristic_prioritises_cooling_over_cpu(self):
        """When both temp is high AND cpu is low, cooling takes priority."""
        obs = _simple_obs(temp=0.80, cpu=0.20)
        assert heuristic_policy(obs) == ActionType.COOLING_MODE

    def test_baseline_registry_has_all_keys(self):
        for key in ("no_action", "random", "heuristic"):
            assert key in BASELINE_POLICIES
            assert callable(BASELINE_POLICIES[key])

    def test_all_policies_usable_in_env(self):
        """Each policy must run for N steps in a real env without crashing."""
        for name, policy in BASELINE_POLICIES.items():
            env = _medium_env(max_steps=20)
            df = _collect_small(env, policy, n=2)
            assert len(df) > 0, f"Policy {name!r} produced no data."


# ---------------------------------------------------------------------------
# 2. Metrics computation
# ---------------------------------------------------------------------------

class TestMetricsComputation:

    def _synthetic_df(self) -> pd.DataFrame:
        """Build a toy 3-episode DataFrame with known values."""
        rows = []
        for ep in range(3):
            n_steps = 10 + ep * 5  # 10, 15, 20
            for s in range(1, n_steps + 1):
                terminated = (s == n_steps) and (ep < 2)  # ep 0, 1 fail; ep 2 truncates
                truncated  = (s == n_steps) and (ep == 2)
                rows.append({
                    "episode_id": ep,
                    "step":       s,
                    "reward":     1.0 if not terminated else -49.0,
                    "terminated": terminated,
                    "truncated":  truncated,
                    "action":     ep % 4,
                    "action_name": ActionType(ep % 4).name,
                })
        return pd.DataFrame(rows)

    def test_n_episodes_correct(self):
        df = self._synthetic_df()
        summary = compute_metrics(df, "test", "test_exp")
        assert summary.n_episodes == 3

    def test_mean_survival_correct(self):
        df = self._synthetic_df()
        summary = compute_metrics(df, "test", "test_exp")
        # episodes have 10, 15, 20 steps → mean = 15
        assert summary.mean_survival == pytest.approx(15.0)

    def test_median_survival_correct(self):
        df = self._synthetic_df()
        summary = compute_metrics(df, "test", "test_exp")
        assert summary.median_survival == pytest.approx(15.0)

    def test_min_max_survival(self):
        df = self._synthetic_df()
        summary = compute_metrics(df, "test", "test_exp")
        assert summary.min_survival == 10
        assert summary.max_survival == 20

    def test_failure_rate(self):
        df = self._synthetic_df()
        summary = compute_metrics(df, "test", "test_exp")
        # episodes 0, 1 fail; episode 2 truncates → failure_rate = 2/3
        assert summary.failure_rate == pytest.approx(2 / 3, abs=1e-6)

    def test_avg_step_reward(self):
        df = self._synthetic_df()
        summary = compute_metrics(df, "test", "test_exp")
        assert summary.avg_step_reward == pytest.approx(df["reward"].mean(), abs=1e-6)

    def test_action_distribution_sums_to_one(self):
        env = _medium_env(max_steps=30)
        df = _collect_small(env, heuristic_policy, n=5)
        summary = compute_metrics(df, "heuristic", "test_dist")
        total = sum(summary.action_distribution.values())
        assert total == pytest.approx(1.0, abs=1e-6)

    def test_action_distribution_has_all_actions(self):
        env = _medium_env(max_steps=30)
        df = _collect_small(env, no_action_policy, n=3)
        summary = compute_metrics(df, "no_action", "test_dist")
        for action in ActionType:
            assert action.name in summary.action_distribution

    def test_no_action_distribution_all_do_nothing(self):
        env = _medium_env(max_steps=30)
        df = _collect_small(env, no_action_policy, n=3)
        summary = compute_metrics(df, "no_action", "test_no_action")
        assert summary.action_distribution["NO_ACTION"] == pytest.approx(1.0, abs=1e-6)
        for name in ("LOAD_SHEDDING", "SUBSYSTEM_RESET", "THERMAL_THROTTLING"):
            assert summary.action_distribution[name] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# 3. ExperimentRunner.run()
# ---------------------------------------------------------------------------

class TestExperimentRunnerRun:

    def _run_experiment(self, tmpdir, name="test_run", fmt="csv",
                        policy=None, n=5) -> EvaluationSummary:
        env = _medium_env(max_steps=30)
        runner = ExperimentRunner(env, base_dir=tmpdir, fmt=fmt)
        return runner.run(
            experiment_name=name,
            policy=policy or no_action_policy,
            policy_name="no_action",
            n_episodes=n,
            seed=0,
        )

    def test_returns_evaluation_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = self._run_experiment(tmpdir)
            assert isinstance(summary, EvaluationSummary)

    def test_experiment_folder_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._run_experiment(tmpdir, name="exp1")
            assert os.path.isdir(os.path.join(tmpdir, "exp1"))

    def test_dataset_csv_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._run_experiment(tmpdir, name="exp_csv", fmt="csv")
            exp_dir = os.path.join(tmpdir, "exp_csv")
            timestamps = os.listdir(exp_dir)
            assert len(timestamps) > 0
            assert os.path.exists(os.path.join(exp_dir, timestamps[0], "no_action", "dataset.csv"))

    def test_dataset_parquet_created(self):
        try:
            import pyarrow  # noqa
        except ImportError:
            pytest.skip("pyarrow not installed")
        with tempfile.TemporaryDirectory() as tmpdir:
            self._run_experiment(tmpdir, name="exp_pq", fmt="parquet")
            exp_dir = os.path.join(tmpdir, "exp_pq")
            timestamps = os.listdir(exp_dir)
            assert len(timestamps) > 0
            assert os.path.exists(os.path.join(exp_dir, timestamps[0], "no_action", "dataset.parquet"))

    def test_metadata_json_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._run_experiment(tmpdir, name="exp_meta")
            exp_dir = os.path.join(tmpdir, "exp_meta")
            timestamps = os.listdir(exp_dir)
            assert len(timestamps) > 0
            assert os.path.exists(os.path.join(exp_dir, timestamps[0], "no_action", "metadata.json"))

    def test_summary_json_created(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self._run_experiment(tmpdir, name="exp_summ")
            exp_dir = os.path.join(tmpdir, "exp_summ")
            timestamps = os.listdir(exp_dir)
            assert len(timestamps) > 0
            assert os.path.exists(os.path.join(exp_dir, timestamps[0], "no_action", "summary.json"))

    def test_summary_n_episodes_matches(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = self._run_experiment(tmpdir, n=7)
            assert summary.n_episodes == 7

    def test_summary_policy_name_stored(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            summary = self._run_experiment(tmpdir)
            assert summary.policy_name == "no_action"

    def test_heuristic_runner_survives_longer_than_no_action(self):
        """
        Heuristic mean_survival ≥ no_action mean_survival.

        Uses telemetry_heuristic_policy: with seeded load noise the original
        heuristic_policy resets healthy spacecraft and does worse than nothing
        (see test_original_heuristic_resets_healthy_spacecraft).
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            env_a = _medium_env(seed=42, max_steps=200)
            env_b = _medium_env(seed=42, max_steps=200)
            runner_a = ExperimentRunner(env_a, base_dir=tmpdir, fmt="csv")
            runner_b = ExperimentRunner(env_b, base_dir=tmpdir, fmt="csv")
            no_action_summ = runner_a.run(
                "no_action_exp", no_action_policy, "no_action", n_episodes=10, seed=42
            )
            heuristic_summ = runner_b.run(
                "heuristic_exp", telemetry_heuristic_policy, "heuristic", n_episodes=10, seed=42
            )
            assert heuristic_summ.mean_survival >= no_action_summ.mean_survival


# ---------------------------------------------------------------------------
# 4. EvaluationSummary save/load round-trip
# ---------------------------------------------------------------------------

class TestEvaluationSummarySerialization:

    def _make_summary(self) -> EvaluationSummary:
        env = _medium_env(max_steps=30)
        df = _collect_small(env, heuristic_policy, n=4)
        return compute_metrics(df, "heuristic", "test_serial")

    def test_save_creates_json(self):
        summary = self._make_summary()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "summary.json")
            summary.save(path)
            assert os.path.exists(path)

    def test_load_roundtrip(self):
        summary = self._make_summary()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "summary.json")
            summary.save(path)
            loaded = EvaluationSummary.load(path)
            assert loaded.n_episodes == summary.n_episodes
            assert loaded.policy_name == summary.policy_name
            assert loaded.mean_survival == pytest.approx(summary.mean_survival, abs=1e-6)
            assert loaded.failure_rate  == pytest.approx(summary.failure_rate,  abs=1e-6)

    def test_all_expected_fields_in_json(self):
        summary = self._make_summary()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "summary.json")
            summary.save(path)
            with open(path) as f:
                data = json.load(f)
            for key in ("experiment_name", "policy_name", "n_episodes", "mean_survival",
                        "median_survival", "min_survival", "max_survival", "failure_rate",
                        "avg_total_reward", "avg_step_reward", "action_distribution",
                        "stratos_version", "timestamp"):
                assert key in data, f"Missing key in summary JSON: {key}"


# ---------------------------------------------------------------------------
# 5. run_comparison()
# ---------------------------------------------------------------------------

class TestRunComparison:

    def test_comparison_returns_all_policies(self):
        env = _medium_env(max_steps=30)
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(env, base_dir=tmpdir, fmt="csv")
            results = runner.run_comparison(
                experiment_name="baseline_compare",
                policies={
                    "no_action": no_action_policy,
                    "heuristic": heuristic_policy,
                },
                n_episodes=5, seed=0,
            )
            assert set(results.keys()) == {"no_action", "heuristic"}

    def test_comparison_json_created(self):
        env = _medium_env(max_steps=30)
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(env, base_dir=tmpdir, fmt="csv")
            runner.run_comparison(
                experiment_name="cmp",
                policies={"no_action": no_action_policy, "heuristic": heuristic_policy},
                n_episodes=4, seed=0,
            )
            timestamps = os.listdir(os.path.join(tmpdir, "cmp"))
            assert len(timestamps) > 0
            assert os.path.exists(os.path.join(tmpdir, "cmp", timestamps[0], "comparison.json"))

    def test_comparison_subfolders_created(self):
        env = _medium_env(max_steps=30)
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(env, base_dir=tmpdir, fmt="csv")
            runner.run_comparison(
                experiment_name="cmp2",
                policies={"no_action": no_action_policy, "heuristic": heuristic_policy},
                n_episodes=4, seed=0,
            )
            timestamps = os.listdir(os.path.join(tmpdir, "cmp2"))
            assert len(timestamps) > 0
            assert os.path.isdir(os.path.join(tmpdir, "cmp2", timestamps[0], "no_action"))
            assert os.path.isdir(os.path.join(tmpdir, "cmp2", timestamps[0], "heuristic"))

    def test_comparison_json_has_both_entries(self):
        env = _medium_env(max_steps=30)
        with tempfile.TemporaryDirectory() as tmpdir:
            runner = ExperimentRunner(env, base_dir=tmpdir, fmt="csv")
            runner.run_comparison(
                experiment_name="cmpj",
                policies={"no_action": no_action_policy, "random": make_random_policy(0)},
                n_episodes=4, seed=0,
            )
            timestamps = os.listdir(os.path.join(tmpdir, "cmpj"))
            assert len(timestamps) > 0
            cmp_path = os.path.join(tmpdir, "cmpj", timestamps[0], "comparison.json")
            with open(cmp_path) as f:
                data = json.load(f)
            assert "no_action" in data
            assert "random" in data


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
