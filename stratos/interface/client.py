"""Client for a running STRATOS OpenEnv server."""

from __future__ import annotations

from typing import Any, Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult

from stratos.interface.models import StratosAction, StratosObservation, StratosState


class StratosEnvClient(EnvClient[StratosAction, StratosObservation, StratosState]):
    def _step_payload(self, action: StratosAction) -> Dict[str, Any]:
        return {"command": action.command}

    def _parse_result(self, payload: Dict[str, Any]) -> StepResult[StratosObservation]:
        done, reward = payload.get("done", False), payload.get("reward")
        obs = StratosObservation(**{**payload["observation"], "done": done, "reward": reward})
        return StepResult(observation=obs, reward=reward, done=done)

    def _parse_state(self, payload: Dict[str, Any]) -> StratosState:
        return StratosState(**payload)
