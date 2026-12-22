"""
STRATOS — Phase 4.1: Experiment Metadata
experiment_metadata.py

Records and persists experiment configuration alongside a collected dataset.
Output is a JSON file stored next to the dataset file.

Usage
-----
meta = ExperimentMetadata.capture(
    env=gym_env,
    n_episodes=100,
    seed=42,
    policy_name="heuristic",
)
meta.save("stratos/logs/dataset_20260305_143200/metadata.json")
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from stratos import __version__
from stratos.contracts import ACTION_NAMES


STRATOS_VERSION: str = __version__


@dataclass
class ExperimentMetadata:
    """
    Captures and serialises experiment configuration for reproducibility.

    Fields
    ------
    timestamp          : ISO-8601 UTC timestamp of collection start
    stratos_version    : STRATOS environment version string
    n_episodes         : Number of episodes collected
    seed               : Base random seed used (None if unseeded)
    policy_name        : Human-readable policy label (e.g. "random", "heuristic")
    radiation_profile  : Dict of fault probabilities / magnitudes from injector
    observation_space  : Description of the observation vector
    action_space       : Number of discrete actions and their names
    extra              : Any additional user-supplied key-value pairs
    """

    timestamp:         str
    stratos_version:   str
    n_episodes:        int
    seed:              Optional[int]
    policy_name:       str
    radiation_profile: Dict[str, Any]
    observation_space: Dict[str, Any]
    action_space:      Dict[str, Any]
    extra:             Dict[str, Any] = field(default_factory=dict)
    # Contract, reward and physics versions. Empty in files written before 0.5.
    versions:          Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------

    @classmethod
    def capture(
        cls,
        env,
        n_episodes: int,
        seed: Optional[int] = None,
        policy_name: str = "random",
        extra: Optional[Dict[str, Any]] = None,
    ) -> ExperimentMetadata:
        """
        Build metadata from a live StratosGymEnv.

        Parameters
        ----------
        env : StratosGymEnv
            The environment being used for collection.
        n_episodes : int
        seed : int | None
        policy_name : str
            Human-readable label for the policy (e.g. "random", "ppo", "heuristic").
        extra : dict | None
            Optional additional fields to embed in the JSON.
        """
        radiation_profile = cls._extract_radiation_profile(env)
        obs_space = {
            "type":   "Box",
            "shape":  list(env.observation_space.shape),
            "low":    float(env.observation_space.low.min()),
            "high":   float(env.observation_space.high.max()),
            "dtype":  str(env.observation_space.dtype),
            "channels": list(env.contract.names),
        }
        action_space = {
            "type":         "Discrete",
            "n":            int(env.action_space.n),
            "action_names": list(ACTION_NAMES),
        }

        return cls(
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            stratos_version=STRATOS_VERSION,
            n_episodes=n_episodes,
            seed=seed,
            policy_name=policy_name,
            radiation_profile=radiation_profile,
            observation_space=obs_space,
            action_space=action_space,
            extra=extra or {},
            versions=env.describe(),
        )

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Write metadata to a JSON file, creating directories as needed."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)

    def to_dict(self) -> Dict[str, Any]:
        """Return metadata as a plain dict."""
        return asdict(self)

    @classmethod
    def load(cls, path: str) -> ExperimentMetadata:
        """Load metadata from a previously saved JSON file."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_radiation_profile(env) -> Dict[str, Any]:
        """Pull fault probabilities from the injector, or return empty dict."""
        injector = env.core.injector
        if injector is None:
            return {"type": "none", "radiation_intensity": 0.0}

        p = injector.profile
        return {
            "type":                 "RadiationProfile",
            **{k: list(v) if isinstance(v, tuple) else v for k, v in asdict(p).items()},
            "p_seu":                p.p_seu,
            "p_latchup":            p.p_latchup,
            "p_telemetry":          p.p_telemetry,
            "seu_mag_range":        list(p.seu_mag_range),
            "latchup_drain_range":  list(p.latchup_drain_range),
            "latchup_heat_range":   list(p.latchup_heat_range),
            "telemetry_noise_max":  p.telemetry_noise_max,
            "seed":                 p.seed,
            "radiation_intensity":  round(
                (p.p_seu + p.p_latchup + p.p_telemetry) / 3.0, 6
            ),
        }

    def __repr__(self) -> str:
        return (
            f"ExperimentMetadata("
            f"timestamp={self.timestamp!r}, "
            f"n_episodes={self.n_episodes}, "
            f"seed={self.seed}, "
            f"policy={self.policy_name!r})"
        )
