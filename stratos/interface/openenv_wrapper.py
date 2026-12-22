"""
OpenEnv interface.

A thin adapter over StratosGymEnv, so both interfaces share one simulator, one
observation builder and one reward function.
"""

from __future__ import annotations

from typing import Any, Optional
from uuid import uuid4

from openenv.core import Environment

from stratos.contracts import COMMAND_TO_ACTION, OBS_V1
from stratos.environment.gym_env import StratosGymEnv
from stratos.interface.models import StratosAction, StratosObservation, StratosState


class StratosOpenEnv(Environment):
    """
    Parameters
    ----------
    env : StratosGymEnv | None
        A configured telemetry-track environment. None uses the defaults with
        the "medium" radiation profile.
    """

    SUPPORTS_CONCURRENT_SESSIONS = True    # no state is shared between instances

    def __init__(self, env: Optional[StratosGymEnv] = None) -> None:
        super().__init__()
        if env is None:
            from stratos.environment.fault_injection import FaultInjector, get_profile
            env = StratosGymEnv(fault_injector=FaultInjector(get_profile("medium")))
        if env.contract is not OBS_V1:
            raise ValueError("OpenEnv only serves the telemetry track; privileged fields must not leak")
        self._env = env
        self._episode_id: Optional[str] = None
        self._done = True

    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None,
              **kwargs: Any) -> "StratosObservation":
        obs, _ = self._env.reset(seed=seed)
        self._episode_id = episode_id or str(uuid4())
        self._done = False
        return self._message(obs, reward=None)

    def step(self, action: StratosAction, timeout_s: Optional[float] = None,
             **kwargs: Any) -> "StratosObservation":
        if self._done:
            raise RuntimeError("Call reset() before step()")
        obs, reward, terminated, truncated, info = self._env.step(COMMAND_TO_ACTION[action.command])
        self._done = terminated or truncated
        return self._message(
            obs, reward=reward, terminated=terminated, truncated=truncated,
            done=self._done, diagnosis=info["diagnosis"],
            metadata={
                "reward_version": info["reward_version"],
                "reason": info["failure_reason"],
                "reward_terms": {k: v for k, v in info.items()
                                 if k.startswith("reward_") and k != "reward_version"},
            },
        )

    @property
    def state(self) -> StratosState:
        return StratosState(
            episode_id=self._episode_id,
            step_count=self._env.core.step_count,
            max_steps=self._env.max_steps,
            done=self._done,
            contracts=self._env.describe(),
        )

    @staticmethod
    def _message(obs, **fields: Any) -> "StratosObservation":
        return StratosObservation(**OBS_V1.as_dict(obs), **fields)
