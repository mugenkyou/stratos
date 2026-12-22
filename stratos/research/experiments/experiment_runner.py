"""
STRATOS — Phase 4.2: Experiment Runner
stratos/experiments/experiment_runner.py

Runs structured simulation experiments across multiple policies and radiation
profiles, computing evaluation metrics and persisting results to disk in a
consistent folder layout.

Folder layout
-------------
runs/
└── <experiment_name>/
    ├── dataset.csv          (or .parquet)
    ├── metadata.json        (ExperimentMetadata)
    └── summary.json         (EvaluationSummary)

Metrics computed
----------------
  mean_survival_time      — average steps per episode
  median_survival_time    — median steps per episode
  min_survival_time       — shortest episode
  max_survival_time       — longest episode
  failure_rate            — fraction of episodes that ended in failure (not timeout)
  average_total_reward    — mean total reward over all episodes
  average_step_reward     — mean per-step reward
  action_distribution     — fraction of steps using each action
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd

from stratos.research.dataset import DatasetBuilder
from stratos.research.dataset.experiment_metadata import ExperimentMetadata, STRATOS_VERSION


# ---------------------------------------------------------------------------
# Evaluation metrics dataclass
# ---------------------------------------------------------------------------

@dataclass
class EvaluationSummary:
    """
    Summary statistics for one completed experiment run.

    Parameters
    ----------
    experiment_name   : Human-readable experiment identifier
    policy_name       : Label of the policy used
    n_episodes        : Episodes collected
    mean_survival     : Mean steps per episode
    median_survival   : Median steps per episode
    min_survival      : Shortest episode length
    max_survival      : Longest episode length
    failure_rate      : Fraction of episodes ending in subsystem failure
    avg_total_reward  : Mean total reward per episode
    avg_step_reward   : Mean per-step reward across all steps
    action_distribution : Fraction of steps spent on each action (0–3)
    stratos_version   : Environment version at collection time
    timestamp         : ISO-8601 UTC timestamp
    extra             : Additional user-specified fields
    """

    experiment_name:     str
    policy_name:         str
    n_episodes:          int
    mean_survival:       float
    median_survival:     float
    min_survival:        int
    max_survival:        int
    failure_rate:        float
    avg_total_reward:    float
    avg_step_reward:     float
    action_distribution: Dict[str, float]
    fault_recovery_rate: float          # fraction of fault steps followed by a clean step
    energy_usage:        float          # mean obs_current_draw across all steps
    stratos_version:     str
    timestamp:           str
    extra:               Dict[str, Any] = field(default_factory=dict)

    def save(self, path: str) -> None:
        """Persist summary to a JSON file, creating directories as needed."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, path: str) -> EvaluationSummary:
        """Load a saved summary JSON."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)

    def __repr__(self) -> str:
        return (
            f"EvaluationSummary(policy={self.policy_name!r}, "
            f"episodes={self.n_episodes}, "
            f"mean_survival={self.mean_survival:.1f}, "
            f"failure_rate={self.failure_rate:.2%})"
        )


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------

def compute_metrics(
    df: pd.DataFrame,
    policy_name: str,
    experiment_name: str,
    extra: Optional[Dict[str, Any]] = None,
) -> EvaluationSummary:
    """
    Compute evaluation statistics from a collected trajectory DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Output of DatasetBuilder.collect().
    policy_name : str
    experiment_name : str
    extra : dict | None
        Additional fields to embed in the summary.

    Returns
    -------
    EvaluationSummary
    """
    from stratos.environment.actions import ActionType

    # Per-episode survival lengths
    ep_lengths = df.groupby("episode_id")["step"].max().astype(int)

    # Per-episode totals
    ep_rewards  = df.groupby("episode_id")["reward"].sum()
    ep_failures = df.groupby("episode_id")["terminated"].any()

    # Action distribution
    action_counts = df["action"].value_counts(normalize=True).sort_index()
    action_dist = {
        ActionType(int(idx)).name: float(frac)
        for idx, frac in action_counts.items()
    }
    # Fill any missing actions with 0.0
    for at in ActionType:
        action_dist.setdefault(at.name, 0.0)

    # --- fault_recovery_rate ---
    # A "recovery" is: a step with any fault flag active, immediately followed by
    # a step with all flags clear (within the same episode).
    fault_flag_cols = [c for c in df.columns
                       if c in {"obs_seu_flag", "obs_latchup_flag",
                                "obs_thermal_fault_flag", "obs_memory_fault_flag",
                                "obs_power_fault_flag"}]
    if fault_flag_cols:
        df_sorted = df.sort_values(["episode_id", "step"])
        any_fault = (df_sorted[fault_flag_cols].sum(axis=1) > 0).values
        # Shift: next step's any_fault within episode
        ep_ids = df_sorted["episode_id"].values
        fault_steps = any_fault[:-1]
        next_clean  = (~any_fault[1:]) & (ep_ids[:-1] == ep_ids[1:])
        fault_recovery_rate = float(next_clean[fault_steps].mean()) if fault_steps.sum() > 0 else 0.0
    else:
        fault_recovery_rate = 0.0

    # --- energy_usage ---
    energy_col = "obs_current_draw" if "obs_current_draw" in df.columns else None
    energy_usage = float(df[energy_col].mean()) if energy_col else 0.0

    return EvaluationSummary(
        experiment_name=experiment_name,
        policy_name=policy_name,
        n_episodes=int(df["episode_id"].nunique()),
        mean_survival=float(ep_lengths.mean()),
        median_survival=float(ep_lengths.median()),
        min_survival=int(ep_lengths.min()),
        max_survival=int(ep_lengths.max()),
        failure_rate=float(ep_failures.mean()),
        avg_total_reward=float(ep_rewards.mean()),
        avg_step_reward=float(df["reward"].mean()),
        action_distribution=action_dist,
        fault_recovery_rate=fault_recovery_rate,
        energy_usage=energy_usage,
        stratos_version=STRATOS_VERSION,
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        extra=extra or {},
    )


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

class ExperimentRunner:
    """
    Runs a structured collection experiment and stores results to disk.

    Parameters
    ----------
    env : StratosGymEnv
        Pre-configured Gymnasium environment.
    base_dir : str
        Root experiments directory. Each run is stored in
        ``<base_dir>/<experiment_name>/``.
    fmt : str
        Dataset export format: ``"csv"`` or ``"parquet"``.

    Example
    -------
    runner = ExperimentRunner(env, base_dir="runs", fmt="csv")
    summary = runner.run(
        experiment_name="heuristic_high_rad",
        policy=heuristic_policy,
        policy_name="heuristic",
        n_episodes=50,
        seed=42,
    )
    print(summary)
    """

    def __init__(
        self,
        env,
        base_dir: str = "runs",
        fmt: str = "csv",
    ) -> None:
        self._env = env
        self._base_dir = base_dir
        self._fmt = fmt

    def run(
        self,
        experiment_name: str,
        policy: Optional[Callable] = None,
        policy_name: str = "unknown",
        n_episodes: int = 50,
        seed: Optional[int] = None,
        extra: Optional[Dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> EvaluationSummary:
        """
        Execute a full experiment: collect, compute metrics, save everything.

        Parameters
        ----------
        experiment_name : str
            Identifier for this run. Used as the subfolder name and in summaries.
        policy : callable | None
            ``policy(obs) -> int``. None → uniform random.
        policy_name : str
            Human-readable label for the policy.
        n_episodes : int
        seed : int | None
        extra : dict | None
            Additional key-value pairs embedded in metadata and summary.
        timestamp : str | None
            Execution timestamp to avoid overwrites. If None, it is generated.

        Returns
        -------
        EvaluationSummary
        """
        if timestamp is None:
            timestamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')

        experiment_dir = os.path.join(self._base_dir, experiment_name, timestamp, policy_name)
        os.makedirs(experiment_dir, exist_ok=True)

        dataset_path = os.path.join(experiment_dir, f"dataset.{self._fmt}")
        metadata_path = os.path.join(experiment_dir, "metadata.json")
        summary_path  = os.path.join(experiment_dir, "summary.json")

        # --- Collect ---
        builder = DatasetBuilder(self._env)
        df = builder.collect(
            n_episodes=n_episodes,
            policy=policy,
            seed=seed,
            save_path=dataset_path,
            fmt=self._fmt,
            policy_name=policy_name,
            extra_metadata=extra,
        )

        # Metadata is saved by DatasetBuilder alongside the dataset.
        # Rename to the canonical metadata.json if paths differ.
        expected_meta = os.path.splitext(dataset_path)[0] + "_metadata.json"
        if os.path.exists(expected_meta) and expected_meta != metadata_path:
            os.replace(expected_meta, metadata_path)

        # --- Metrics ---
        summary = compute_metrics(
            df=df,
            policy_name=policy_name,
            experiment_name=experiment_name,
            extra=extra,
        )
        summary.save(summary_path)

        return summary

    def run_comparison(
        self,
        experiment_name: str,
        policies: Dict[str, Callable],
        n_episodes: int = 50,
        seed: int = 0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, EvaluationSummary]:
        """
        Run the same environment configuration with multiple policies side-by-side.

        Each policy gets its own subdirectory under ``<base_dir>/<experiment_name>/``.

        Parameters
        ----------
        experiment_name : str
        policies : dict of {policy_name: callable}
        n_episodes : int
        seed : int
        extra : dict | None

        Returns
        -------
        dict of {policy_name: EvaluationSummary}
        """
        results: Dict[str, EvaluationSummary] = {}
        timestamp = datetime.now().strftime('%Y_%m_%d_%H_%M_%S')

        for name, policy in policies.items():
            results[name] = self.run(
                experiment_name=experiment_name,
                policy=policy,
                policy_name=name,
                n_episodes=n_episodes,
                seed=seed,
                extra=extra,
                timestamp=timestamp,
            )

        # Write a combined comparison JSON at the top-level experiment dir
        comparison_path = os.path.join(self._base_dir, experiment_name, timestamp, "comparison.json")
        comparison = {name: asdict(summary) for name, summary in results.items()}
        os.makedirs(os.path.dirname(comparison_path), exist_ok=True)
        with open(comparison_path, "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2)

        return results
