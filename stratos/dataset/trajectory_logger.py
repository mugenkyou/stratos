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

# Multi-episode collection with auto-save:
builder = DatasetBuilder(gym_env)
df = builder.collect(
    n_episodes=100,
    seed=42,
    save_path="stratos/logs",       # directory → auto-named .parquet + metadata.json
    policy_name="heuristic",
)
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
import pandas as pd

from stratos.environment.state_model import SubsystemState
from stratos.environment.fault_injection import FaultEvent
from stratos.environment.actions import ActionType
from .experiment_metadata import ExperimentMetadata


# ---------------------------------------------------------------------------
# Filename helpers
# ---------------------------------------------------------------------------

def generate_dataset_filename(fmt: str = "parquet") -> str:
    """
    Return a timestamped dataset filename.
    Example: ``stratos_dataset_2026_03_05_14_32.parquet``
    """
    ts = datetime.now(timezone.utc).strftime("%Y_%m_%d_%H_%M")
    return f"stratos_dataset_{ts}.{fmt}"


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
        save_path: Optional[str] = None,
        fmt: str = "parquet",
        policy_name: str = "random",
        extra_metadata: Optional[dict] = None,
    ) -> pd.DataFrame:
        """
        Collect trajectory data across N episodes.

        Parameters
        ----------
        n_episodes : int
            Number of episodes to run.
        policy : callable | None
            ``policy(obs: np.ndarray) -> int``. None → uniform random actions.
        seed : int | None
            Base seed for episode resets (episode i uses seed+i).
        save_path : str | None
            Where to persist the dataset after collection.

            - **Directory path** (e.g. ``"stratos/logs"``) — dataset is saved
              as ``<dir>/stratos_dataset_<timestamp>.<fmt>`` and metadata is
              written to ``<dir>/stratos_dataset_<timestamp>_metadata.json``.
            - **Full file path** (e.g. ``"logs/run1.csv"``) — dataset written
              to that exact path; metadata written alongside as
              ``"logs/run1_metadata.json"``.
            - None → dataset returned only in memory, nothing written.

        fmt : str
            Export format when save_path is a directory: ``"parquet"`` (default)
            or ``"csv"``.
        policy_name : str
            Human-readable policy label embedded in metadata JSON.
        extra_metadata : dict | None
            Additional key-value pairs to embed in the metadata JSON.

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

        df = pd.concat(all_frames, ignore_index=True)

        # ------------------------------------------------------------------
        # Auto-persist if save_path provided
        # ------------------------------------------------------------------
        if save_path is not None:
            resolved_path, meta_path = self._resolve_paths(save_path, fmt)
            self._write_dataset(df, resolved_path)

            meta = ExperimentMetadata.capture(
                env=self._env,
                n_episodes=n_episodes,
                seed=seed,
                policy_name=policy_name,
                extra=extra_metadata,
            )
            meta.save(meta_path)

        return df

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_paths(save_path: str, fmt: str) -> tuple[str, str]:
        """
        Determine dataset and metadata file paths from save_path.

        If save_path is a directory (or doesn't end with a known extension),
        generate a timestamped filename inside it. If it ends with .csv or
        .parquet, use it directly.
        """
        known_exts = (".csv", ".parquet")
        _, ext = os.path.splitext(save_path)

        if ext.lower() in known_exts:
            # Explicit file path
            dataset_path = save_path
            base = os.path.splitext(save_path)[0]
            meta_path   = base + "_metadata.json"
        else:
            # Directory — generate timestamped name
            filename = generate_dataset_filename(fmt)
            dataset_path = os.path.join(save_path, filename)
            base = os.path.splitext(dataset_path)[0]
            meta_path   = base + "_metadata.json"

        return dataset_path, meta_path

    @staticmethod
    def _write_dataset(df: pd.DataFrame, path: str) -> None:
        """Write DataFrame to path; auto-detect format from extension."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        _, ext = os.path.splitext(path)
        if ext.lower() == ".csv":
            df.to_csv(path, index=False)
        else:
            try:
                import pyarrow  # noqa: F401
                df.to_parquet(path, index=False)
            except ImportError:
                # Fallback to CSV if pyarrow not available
                csv_fallback = os.path.splitext(path)[0] + ".csv"
                df.to_csv(csv_fallback, index=False)
