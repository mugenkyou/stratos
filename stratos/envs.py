"""
Gymnasium environments that share the runner's scenarios.

    gymnasium.make("Stratos/FaultRecovery-v1", radiation="high")
    gymnasium.make("Stratos/FaultRecovery-Hard-v1")

reset(seed=N) gives the same episode as seed N in a manifest with the same
settings. Changing what an ID means requires a new version number.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import gymnasium as gym

from stratos.runner.manifest import Manifest
from stratos.runner.scenario import build_env


class FaultRecoveryEnv(gym.Env):
    """
    Parameters
    ----------
    scenario : settings of the manifest's "scenario" section
    preset, max_steps, reward : as in a manifest
    track : "telemetry", or "privileged" for a reference policy
    """

    metadata = {"render_modes": []}

    def __init__(self, scenario: Optional[Dict[str, Any]] = None, preset: str = "default_v1",
                 max_steps: int = 1000, reward: str = "v2", track: str = "telemetry",
                 render_mode: Optional[str] = None, **scenario_settings: Any) -> None:
        if render_mode is not None:
            raise ValueError("this environment has no render modes; use `stratos serve`")
        self.manifest = Manifest(
            engine={"preset": preset, "max_steps": max_steps}, reward=reward,
            scenario={**(scenario or {}), **scenario_settings}, controllers=["no_action"])
        self.track = track
        self.env = build_env(self.manifest, 0, track=track)
        self.observation_space, self.action_space = self.env.observation_space, self.env.action_space

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.episode_seed = seed if seed is not None else int(self.np_random.integers(2**31 - 1))
        self.env = build_env(self.manifest, self.episode_seed, track=self.track)
        return self.env.reset(seed=self.episode_seed)

    def step(self, action):
        return self.env.step(action)

    @property
    def core(self):
        """The simulator: true state, history and fault log."""
        return self.env.core
