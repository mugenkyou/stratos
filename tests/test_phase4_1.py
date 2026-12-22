"""
STRATOS — Phase 4.1: Dataset Persistence Tests
tests/test_phase4_1.py

Validates:
  1. save_path (directory)   — auto-named Parquet + metadata JSON created
  2. save_path (explicit file path) — exact path used, metadata alongside
  3. CSV export via save_path
  4. Parquet export via save_path
  5. Metadata JSON contents — all required fields present and correct
  6. Directory auto-creation
  7. generate_dataset_filename  — correct format
  8. ExperimentMetadata standalone — capture, save, load round-trip
  9. collect() still returns DataFrame regardless of save_path
 10. All Phase 1–4 tests unaffected (implicit via full suite)
"""

import json
import os
import tempfile

import pytest

from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES
from stratos.contracts import ACTION_NAMES
from stratos.research.dataset import (
    DatasetBuilder,
    TrajectoryLogger,
    ExperimentMetadata,
    generate_dataset_filename,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_env(seed: int = 42) -> StratosGymEnv:
    p = INTENSITY_PROFILES["medium"]
    from stratos.environment import RadiationProfile
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosGymEnv(track="privileged",
        fault_injector=FaultInjector(profile),
        max_steps=40,
    )


def _make_no_fault_env() -> StratosGymEnv:
    return StratosGymEnv(track="privileged", max_steps=30)


# ---------------------------------------------------------------------------
# 1 + 4. Directory save_path → auto-named Parquet + metadata
# ---------------------------------------------------------------------------

class TestSavePathDirectory:

    def test_parquet_file_created(self):
        try:
            import pyarrow  # noqa
        except ImportError:
            pytest.skip("pyarrow not installed")

        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            df = builder.collect(n_episodes=3, seed=0, save_path=tmpdir, fmt="parquet")
            parquets = [f for f in os.listdir(tmpdir) if f.endswith(".parquet")]
            assert len(parquets) == 1, "Exactly one .parquet file must be created."

    def test_metadata_json_created_alongside_parquet(self):
        try:
            import pyarrow  # noqa
        except ImportError:
            pytest.skip("pyarrow not installed")

        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            builder.collect(n_episodes=2, seed=0, save_path=tmpdir, fmt="parquet")
            jsons = [f for f in os.listdir(tmpdir) if f.endswith("_metadata.json")]
            assert len(jsons) == 1

    def test_csv_file_created(self):
        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            builder.collect(n_episodes=3, seed=0, save_path=tmpdir, fmt="csv")
            csvs = [f for f in os.listdir(tmpdir) if f.endswith(".csv")]
            assert len(csvs) == 1, "Exactly one .csv file must be created."

    def test_metadata_json_created_alongside_csv(self):
        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            builder.collect(n_episodes=2, seed=0, save_path=tmpdir, fmt="csv")
            jsons = [f for f in os.listdir(tmpdir) if f.endswith("_metadata.json")]
            assert len(jsons) == 1

    def test_returns_dataframe_regardless_of_save(self):
        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            df = builder.collect(n_episodes=2, seed=0, save_path=tmpdir, fmt="csv")
            assert hasattr(df, "to_csv"), "Must return a pandas DataFrame."
            assert len(df) > 0


# ---------------------------------------------------------------------------
# 2 + 3. Explicit file path → exact name used, metadata alongside
# ---------------------------------------------------------------------------

class TestSavePathExplicitFile:

    def test_csv_at_exact_path(self):
        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            target = os.path.join(tmpdir, "my_run.csv")
            builder.collect(n_episodes=2, seed=0, save_path=target)
            assert os.path.exists(target)

    def test_metadata_alongside_explicit_csv(self):
        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            target = os.path.join(tmpdir, "my_run.csv")
            builder.collect(n_episodes=2, seed=0, save_path=target)
            meta_path = os.path.join(tmpdir, "my_run_metadata.json")
            assert os.path.exists(meta_path)

    def test_parquet_at_exact_path(self):
        try:
            import pyarrow  # noqa
        except ImportError:
            pytest.skip("pyarrow not installed")

        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            target = os.path.join(tmpdir, "my_run.parquet")
            builder.collect(n_episodes=2, seed=0, save_path=target)
            assert os.path.exists(target)


# ---------------------------------------------------------------------------
# 5. Metadata JSON content
# ---------------------------------------------------------------------------

class TestMetadataContents:

    def _get_metadata(self, tmpdir: str, **collect_kwargs) -> dict:
        env = _make_env()
        builder = DatasetBuilder(env)
        builder.collect(save_path=tmpdir, fmt="csv", **collect_kwargs)
        json_files = [f for f in os.listdir(tmpdir) if f.endswith("_metadata.json")]
        assert json_files
        with open(os.path.join(tmpdir, json_files[0])) as f:
            return json.load(f)

    def test_timestamp_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = self._get_metadata(tmpdir, n_episodes=2, seed=0)
            assert "timestamp" in meta
            assert len(meta["timestamp"]) > 0

    def test_n_episodes_correct(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = self._get_metadata(tmpdir, n_episodes=3, seed=0)
            assert meta["n_episodes"] == 3

    def test_seed_recorded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = self._get_metadata(tmpdir, n_episodes=2, seed=77)
            assert meta["seed"] == 77

    def test_policy_name_recorded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = self._get_metadata(tmpdir, n_episodes=2, seed=0, policy_name="test_policy")
            assert meta["policy_name"] == "test_policy"

    def test_stratos_version_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = self._get_metadata(tmpdir, n_episodes=2, seed=0)
            assert "stratos_version" in meta
            assert isinstance(meta["stratos_version"], str)

    def test_observation_space_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = self._get_metadata(tmpdir, n_episodes=2, seed=0)
            obs_space = meta["observation_space"]
            assert obs_space["type"] == "Box"
            assert obs_space["shape"] == [13]
            assert "channels" in obs_space

    def test_action_space_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = self._get_metadata(tmpdir, n_episodes=2, seed=0)
            act_space = meta["action_space"]
            assert act_space["type"] == "Discrete"
            assert act_space["n"] == 8
            assert act_space["action_names"] == list(ACTION_NAMES)

    def test_radiation_profile_present(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            meta = self._get_metadata(tmpdir, n_episodes=2, seed=0)
            assert "radiation_profile" in meta
            assert "radiation_intensity" in meta["radiation_profile"]

    def test_extra_metadata_embedded(self):
        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            builder.collect(
                n_episodes=2, seed=0, save_path=tmpdir, fmt="csv",
                extra_metadata={"experiment_tag": "unit_test", "version": 42},
            )
            json_files = [f for f in os.listdir(tmpdir) if f.endswith("_metadata.json")]
            with open(os.path.join(tmpdir, json_files[0])) as f:
                meta = json.load(f)
            assert meta["extra"]["experiment_tag"] == "unit_test"
            assert meta["extra"]["version"] == 42

    def test_no_fault_radiation_profile_is_none_type(self):
        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as tmpdir:
            builder.collect(n_episodes=2, seed=0, save_path=tmpdir, fmt="csv")
            json_files = [f for f in os.listdir(tmpdir) if f.endswith("_metadata.json")]
            with open(os.path.join(tmpdir, json_files[0])) as f:
                meta = json.load(f)
            assert meta["radiation_profile"]["type"] == "none"


# ---------------------------------------------------------------------------
# 6. Directory auto-creation
# ---------------------------------------------------------------------------

class TestDirectoryAutoCreation:

    def test_nested_dir_created(self):
        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as base:
            nested = os.path.join(base, "stratos", "logs", "run1")
            builder.collect(n_episodes=2, seed=0, save_path=nested, fmt="csv")
            assert os.path.isdir(nested)

    def test_explicit_path_dir_created(self):
        env = _make_no_fault_env()
        builder = DatasetBuilder(env)
        with tempfile.TemporaryDirectory() as base:
            target = os.path.join(base, "deep", "nested", "data.csv")
            builder.collect(n_episodes=2, seed=0, save_path=target)
            assert os.path.exists(target)


# ---------------------------------------------------------------------------
# 7. generate_dataset_filename
# ---------------------------------------------------------------------------

class TestGenerateFilename:

    def test_parquet_extension(self):
        name = generate_dataset_filename("parquet")
        assert name.endswith(".parquet")

    def test_csv_extension(self):
        name = generate_dataset_filename("csv")
        assert name.endswith(".csv")

    def test_filename_starts_with_prefix(self):
        name = generate_dataset_filename()
        assert name.startswith("stratos_dataset_")

    def test_filename_contains_timestamp(self):
        from datetime import datetime, timezone
        name = generate_dataset_filename()
        year = datetime.now(timezone.utc).strftime("%Y")
        assert year in name


# ---------------------------------------------------------------------------
# 8. ExperimentMetadata standalone — capture, save, load round-trip
# ---------------------------------------------------------------------------

class TestExperimentMetadataStandalone:

    def test_capture_returns_metadata(self):
        env = _make_env()
        env.reset()
        meta = ExperimentMetadata.capture(env, n_episodes=10, seed=5)
        assert isinstance(meta, ExperimentMetadata)
        assert meta.n_episodes == 10
        assert meta.seed == 5

    def test_save_and_load_roundtrip(self):
        env = _make_env()
        env.reset()
        meta = ExperimentMetadata.capture(env, n_episodes=5, seed=99, policy_name="heuristic")
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "metadata.json")
            meta.save(path)
            loaded = ExperimentMetadata.load(path)
            assert loaded.n_episodes == 5
            assert loaded.seed == 99
            assert loaded.policy_name == "heuristic"
            assert loaded.stratos_version == meta.stratos_version

    def test_to_dict_has_all_expected_keys(self):
        env = _make_no_fault_env()
        env.reset()
        meta = ExperimentMetadata.capture(env, n_episodes=3)
        d = meta.to_dict()
        for key in ("timestamp", "stratos_version", "n_episodes", "seed",
                    "policy_name", "radiation_profile", "observation_space",
                    "action_space", "extra"):
            assert key in d, f"Missing key in metadata dict: {key}"

    def test_repr_is_readable(self):
        env = _make_no_fault_env()
        env.reset()
        meta = ExperimentMetadata.capture(env, n_episodes=1)
        r = repr(meta)
        assert "ExperimentMetadata" in r


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
