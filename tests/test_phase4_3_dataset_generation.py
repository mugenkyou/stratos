import os
import shutil
import time

import pandas as pd

from stratos.contracts import PRIVILEGED_V1
from stratos.environment.gym_env import StratosGymEnv
from stratos.research.dataset.trajectory_logger import dataset_columns
from stratos.research.experiments.experiment_runner import ExperimentRunner


def test_dataset_unique_run_directory_and_not_overwritten():
    env = StratosGymEnv(track="privileged", seed=42)
    runner = ExperimentRunner(env, base_dir="tests/temp_runs", fmt="csv")
    
    # Run twice
    runner.run(experiment_name="test_exp", policy_name="test_pol", n_episodes=2, seed=42)
    time.sleep(1.1)
    runner.run(experiment_name="test_exp", policy_name="test_pol", n_episodes=2, seed=43)
    
    # Check that runs/test_exp contains at least two timestamp folders
    exp_dir = "tests/temp_runs/test_exp"
    assert os.path.exists(exp_dir)
    
    timestamps = [d for d in os.listdir(exp_dir) if os.path.isdir(os.path.join(exp_dir, d))]
    assert len(timestamps) >= 2, "There should be two separate timestamp directories"
    
    # Cleanup
    shutil.rmtree("tests/temp_runs")

def test_dataset_contains_next_state():
    env = StratosGymEnv(track="privileged", seed=42)
    runner = ExperimentRunner(env, base_dir="tests/temp_runs", fmt="csv")
    
    summary = runner.run(experiment_name="test_exp", policy_name="test_pol", n_episodes=1, seed=42)
    
    # Locate dataset
    exp_dir = "tests/temp_runs/test_exp"
    timestamps = os.listdir(exp_dir)
    dataset_path = os.path.join(exp_dir, timestamps[0], "test_pol", "dataset.csv")
    
    df = pd.read_csv(dataset_path)
    
    # Check for next_obs_
    assert "obs_voltage" in df.columns
    assert "next_obs_voltage" in df.columns
    assert "next_obs_battery_soc" in df.columns
    
    # Check for new columns
    assert "episode_length" in df.columns
    assert "policy_name" in df.columns
    assert list(df.columns) == dataset_columns(PRIVILEGED_V1)
    
    # Verify values logic
    assert df.loc[0, "obs_voltage"] > 0
    assert df.loc[0, "next_obs_voltage"] > 0
    
    # Check that next_obs matches the next step's obs within the same episode
    if len(df) > 1:
        assert df.loc[0, "next_obs_voltage"] == df.loc[1, "obs_voltage"]
        assert df.loc[0, "episode_length"] == 1
        assert df.loc[1, "episode_length"] == 2
        
    assert (df["policy_name"] == "test_pol").all()
        
    shutil.rmtree("tests/temp_runs")

def test_dataset_changes_between_runs():
    env = StratosGymEnv(track="privileged", max_steps=50) # Keep tests fast
    runner = ExperimentRunner(env, base_dir="tests/temp_runs", fmt="csv")
    
    # Run with two different seeds to ensure different results
    runner.run(experiment_name="test_exp", policy_name="test_pol", n_episodes=2, seed=1)
    time.sleep(1.1)
    runner.run(experiment_name="test_exp", policy_name="test_pol", n_episodes=2, seed=2)
    
    exp_dir = "tests/temp_runs/test_exp"
    timestamps = sorted(os.listdir(exp_dir))
    
    df1 = pd.read_csv(os.path.join(exp_dir, timestamps[0], "test_pol", "dataset.csv"))
    df2 = pd.read_csv(os.path.join(exp_dir, timestamps[1], "test_pol", "dataset.csv"))
    
    # Values should differ because physics/actions are sensitive to seed
    assert not df1["obs_battery_soc"].equals(df2["obs_battery_soc"])
    
    shutil.rmtree("tests/temp_runs")
