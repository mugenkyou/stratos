"""
Dataset generation for training and causal analysis.

Records episodes as pandas DataFrames, CSV or Parquet. The observation columns
follow the environment's contract (11 telemetry or 13 privileged fields).

These are research datasets: the true_* and fault_type columns hold hidden
simulator truth. AUDIT_COLUMNS lists them, and split_audit=True writes them to a
separate file. Benchmark runs use stratos.runner,
which always separates them.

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
from stratos.contracts import ACTION_NAMES, PRIVILEGED_V1, ObservationContract
from .experiment_metadata import ExperimentMetadata

# Bump when a column is added, removed or changes meaning.
DATASET_SCHEMA_VERSION = 2
AUDIT_COLUMNS = ("true_battery", "true_temperature", "true_cpu", "true_comms", "fault_type")
KEY_COLUMNS = ("episode_id", "episode_seed", "step")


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


def dataset_columns(contract: ObservationContract) -> List[str]:
    return [
        "episode_id", "step",
        *(f"obs_{k}" for k in contract.names),
        *(f"next_obs_{k}" for k in contract.names),
        *AUDIT_COLUMNS,
        "action", "action_name", "policy_name",
        "reward", "episode_return", "episode_length", "terminated", "truncated",
        "episode_seed", "timestamp", "obs_contract", "reward_version", "schema_version",
    ]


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
        Static radiation intensity channel value for this episode (0-1).
    contract : ObservationContract
        Layout of the logged observations; sets the obs_* column names.
    """

    COLUMNS = dataset_columns(PRIVILEGED_V1)

    def __init__(self, episode_id: int, radiation_intensity: float = 0.0,
                 policy_name: str = "unknown",
                 contract: ObservationContract = PRIVILEGED_V1,
                 episode_seed: Optional[int] = None, reward_version: str = "") -> None:
        self._episode_id = episode_id
        self._episode_seed = episode_seed
        self._reward_version = reward_version
        self._radiation_intensity = radiation_intensity
        self._policy_name = policy_name
        self._contract = contract
        self.COLUMNS = dataset_columns(contract)
        self._rows: List[dict] = []
        self._episode_return = 0.0

    def log_step(
        self,
        step: int,
        obs: np.ndarray,
        next_obs: np.ndarray,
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
        obs : np.ndarray
            Observation the action was chosen from, in contract order.
        next_obs : np.ndarray
            Next observation vector after taking action.
        true_state : SubsystemState
            Unperturbed true satellite state at this step.
        fault_event : FaultEvent | None
            Fault that fired this step, or None.
        action : int
            action_v1 ID (0-7).
        reward : float
        terminated : bool
        truncated : bool
        """
        # Build obs columns {obs_voltage: ..., obs_current_draw: ..., ...}
        obs_row = {f"obs_{k}": v for k, v in self._contract.as_dict(obs).items()}
        next_obs_row = {f"next_obs_{k}": v for k, v in self._contract.as_dict(next_obs).items()}

        self._episode_return += float(reward)

        self._rows.append({
            "episode_id":     self._episode_id,
            "step":           step,
            **obs_row,
            **next_obs_row,
            "true_battery":   true_state.battery_level,
            "true_temperature": true_state.temperature,
            "true_cpu":       true_state.cpu_health,
            "true_comms":     true_state.communication_health,
            "fault_type":     fault_event.fault_type.name if fault_event else None,
            "action":         int(action),
            "action_name":    ActionType(action).name,
            "policy_name":    self._policy_name,
            "reward":         float(reward),
            "episode_return": self._episode_return,
            "episode_length": step,
            "terminated":     bool(terminated),
            "truncated":      bool(truncated),
            "episode_seed":   self._episode_seed,
            "timestamp":      datetime.now(timezone.utc).isoformat(),
            "obs_contract":   self._contract.name,
            "reward_version": self._reward_version,
            "schema_version": DATASET_SCHEMA_VERSION,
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
        split_audit: bool = False,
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
        split_audit : bool
            Write the hidden-truth columns to ``<name>_audit.<ext>`` and leave
            them out of the main file. The returned DataFrame has both.

        Returns
        -------
        pd.DataFrame
            Combined DataFrame with all episodes. Each row is one timestep.
        """
        all_frames: List[pd.DataFrame] = []

        # Resolve paths beforehand if save_path is provided
        resolved_path = None
        meta_path = None
        if save_path is not None:
            resolved_path, meta_path = self._resolve_paths(save_path, fmt)
            # Remove existing dataset array if appending incrementally
            if os.path.exists(resolved_path):
                os.remove(resolved_path)

        for ep_id in range(n_episodes):
            ep_seed = (seed + ep_id) if seed is not None else None
            obs, _ = self._env.reset(seed=ep_seed)

            logger = TrajectoryLogger(
                episode_id=ep_id,
                radiation_intensity=self._env.radiation_intensity,
                policy_name=policy_name,
                contract=self._env.contract,
                episode_seed=self._env.episode_seed,
                reward_version=self._env.describe()["reward_version"],
            )

            terminated = truncated = False
            step = 0
            
            while not (terminated or truncated):
                current_obs = obs
                
                if policy is not None:
                    action = int(policy(current_obs))
                else:
                    action = int(self._env.action_space.sample())

                obs, reward, terminated, truncated, info = self._env.step(action)
                next_obs = obs
                step += 1

                # From the engine: the public info of a telemetry env omits it.
                events = self._env.core.events_at(step)
                fault_event = events[0] if events else None

                logger.log_step(
                    step=step,
                    obs=current_obs,
                    next_obs=next_obs,
                    true_state=self._env.core.state,
                    fault_event=fault_event,
                    action=action,
                    reward=reward,
                    terminated=terminated,
                    truncated=truncated,
                )

            ep_df = logger.to_dataframe()
            all_frames.append(ep_df)
            
            # ------------------------------------------------------------------
            # Incremental save
            # ------------------------------------------------------------------
            if resolved_path is not None:
                os.makedirs(os.path.dirname(resolved_path) if os.path.dirname(resolved_path) else ".", exist_ok=True)
                _, ext = os.path.splitext(resolved_path)
                if ext.lower() == ".csv":
                    hdr = not os.path.exists(resolved_path)
                    ep_df.to_csv(resolved_path, mode='a', header=hdr, index=False)
                else:
                    # Parquet has no append: rewrite with every episode so far.
                    pd.concat(all_frames, ignore_index=True).to_parquet(resolved_path, index=False)

        df = pd.concat(all_frames, ignore_index=True)
        if split_audit and resolved_path is not None:
            base, ext = os.path.splitext(resolved_path)
            self._write_dataset(df.drop(columns=list(AUDIT_COLUMNS)), resolved_path)
            self._write_dataset(df[[*KEY_COLUMNS, *AUDIT_COLUMNS]], f"{base}_audit{ext}")

        # ------------------------------------------------------------------
        # Post-collection metadata save
        # ------------------------------------------------------------------
        if save_path is not None and meta_path is not None:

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
    def _resolve_paths(save_path: str, fmt: str) -> tuple:
        """
        Determine dataset and metadata file paths from save_path.
        """
        known_exts = (".csv", ".parquet")
        _, ext = os.path.splitext(save_path)

        if ext.lower() in known_exts:
            dataset_path = save_path
            base = os.path.splitext(save_path)[0]
            meta_path   = base + "_metadata.json"
        else:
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
            df.to_parquet(path, index=False)
