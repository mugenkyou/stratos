"""
STRATOS — Phase 4: Dataset Generation
trajectory_logger.py

Records full episode trajectories (true state + telemetry + faults + actions +
rewards) and exports them as pandas DataFrames, CSV, or Parquet.

Usage
-----
logger = TrajectoryLogger(episode_id=0)
logger.log_step(step, obs_array, true_state, fault_event, action_int, reward, terminated, truncated)
df = logger.to_dataframe()
logger.to_csv("logs/ep0.csv")

# Multi-episode collection:
builder = DatasetBuilder(gym_env)
df = builder.collect(n_episodes=100)
df.to_csv("logs/dataset.csv", index=False)
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from stratos.environment.state_model import SubsystemState
from stratos.environment.fault_injection import FaultEvent
from stratos.environment.actions import ActionType


# ---------------------------------------------------------------------------
# Single-episode logger
# ---------------------------------------------------------------------------

class TrajectoryLogger:
    """
    Records all step data for a single episode.

    Parameters
    ----------
    episode_id : int
        Identifier embedded in every row of the output DataFrame.
    radiation_intensity : float
        Static radiation intensity channel value for this episode (0–1).
    """

    COLUMNS = [
        "episode_id", "step",
        # Observation (telemetry — may be noisy)
        "obs_battery", "obs_temperature", "obs_cpu_health",
        "obs_comms_health", "obs_radiation",
        # True internal state
        "true_battery", "true_temperature", "true_cpu", "true_comms",
        # Fault metadata
        "fault_type",
        # Action metadata
        "action", "action_name",
        # RL quantities
        "reward", "terminated", "truncated",
    ]

    def __init__(self, episode_id: int, radiation_intensity: float = 0.0) -> None:
        self._episode_id = episode_id
        self._radiation_intensity = radiation_intensity
        self._rows: List[dict] = []

    def log_step(
        self,
        step: int,
        obs: np.ndarray,
        true_state: SubsystemState,
        fault_event: Optional[FaultEvent],
        action: int,
        reward: float,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """
        Record one timestep.

        Parameters
        ----------
        obs : np.ndarray, shape (5,)
            Observation vector from StratosGymEnv (may include telemetry noise).
        true_state : SubsystemState
            Unperturbed true satellite state at this step.
        fault_event : FaultEvent | None
            Fault that fired this step, or None.
        action : int
            ActionType int value (0–3).
        reward : float
        terminated : bool
        truncated : bool
        """
        self._rows.append({
            "episode_id":    self._episode_id,
            "step":          step,
            "obs_battery":   float(obs[0]),
            "obs_temperature": float(obs[1]),
            "obs_cpu_health":  float(obs[2]),
            "obs_comms_health": float(obs[3]),
            "obs_radiation":   float(obs[4]),
            "true_battery":    true_state.battery_level,
            "true_temperature": true_state.temperature,
            "true_cpu":        true_state.cpu_health,
            "true_comms":      true_state.communication_health,
            "fault_type":      fault_event.fault_type.name if fault_event else None,
            "action":          int(action),
            "action_name":     ActionType(action).name,
            "reward":          float(reward),
            "terminated":      bool(terminated),
            "truncated":       bool(truncated),
        })

    def to_dataframe(self) -> pd.DataFrame:
        """Return all logged steps as a pandas DataFrame."""
        return pd.DataFrame(self._rows, columns=self.COLUMNS)

    def to_csv(self, path: str) -> None:
        """Write episode trajectory to CSV."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self.to_dataframe().to_csv(path, index=False)

    def to_parquet(self, path: str) -> None:
        """
        Write episode trajectory to Parquet.
        Requires pyarrow. Raises ImportError with a clear message if absent.
        """
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            raise ImportError(
                "pyarrow is required for Parquet export. "
                "Install it with: pip install pyarrow"
            )
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self.to_dataframe().to_parquet(path, index=False)

    def __len__(self) -> int:
        return len(self._rows)

    def __repr__(self) -> str:
        return f"TrajectoryLogger(episode_id={self._episode_id}, steps={len(self)})"


# ---------------------------------------------------------------------------
# Multi-episode dataset builder
# ---------------------------------------------------------------------------

class DatasetBuilder:
    """
    Runs N episodes on a StratosGymEnv and returns a combined DataFrame.

    Parameters
    ----------
    env : StratosGymEnv
        The Gymnasium environment to collect from.
    """

    def __init__(self, env) -> None:
        self._env = env

    def collect(
        self,
        n_episodes: int = 100,
        policy=None,
        seed: Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Collect trajectory data across N episodes.

        Parameters
        ----------
        n_episodes : int
            Number of episodes to run.
        policy : callable | None
            `policy(obs: np.ndarray) -> int`. None → uniform random actions.
        seed : int | None
            Base seed for episode resets (episode i uses seed+i for reproducibility).

        Returns
        -------
        pd.DataFrame
            Combined DataFrame with all episodes. Each row is one timestep.
        """
        all_frames: List[pd.DataFrame] = []

        for ep_id in range(n_episodes):
            ep_seed = (seed + ep_id) if seed is not None else None
            obs, _ = self._env.reset(seed=ep_seed)

            logger = TrajectoryLogger(
                episode_id=ep_id,
                radiation_intensity=self._env.radiation_intensity,
            )

            terminated = truncated = False
            step = 0

            while not (terminated or truncated):
                if policy is not None:
                    action = int(policy(obs))
                else:
                    action = int(self._env.action_space.sample())

                obs, reward, terminated, truncated, info = self._env.step(action)
                step += 1

                # Retrieve fault event from core env history
                core_history = self._env.core.history
                last_record = core_history[-1] if core_history else {}
                fault_type_name = last_record.get("fault_type")
                fault_event = None
                if fault_type_name and self._env.core.fault_log:
                    # Find the most recent matching fault event
                    matching = [
                        e for e in self._env.core.fault_log
                        if e["fault_type"] == fault_type_name and e["step"] == step
                    ]
                    if matching:
                        # Reconstruct a minimal FaultEvent-like object for logging
                        from stratos.environment.fault_injection import FaultEvent as FE, FaultType as FT
                        fault_event = FE(
                            fault_type=FT(fault_type_name),
                            step=step,
                            subsystem=matching[0]["subsystem"],
                            magnitude=matching[0]["magnitude"],
                        )

                logger.log_step(
                    step=step,
                    obs=obs,
                    true_state=self._env.core.state,
                    fault_event=fault_event,
                    action=action,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                )

            all_frames.append(logger.to_dataframe())

        return pd.concat(all_frames, ignore_index=True)
