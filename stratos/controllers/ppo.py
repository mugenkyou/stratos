"""
PPO checkpoints as controllers. Needs the [rl] extra.

SB3 checkpoints contain pickled objects: only load files you trust.
"""

from __future__ import annotations

from typing import Any, Dict

from stratos.contracts import (
    PRIVILEGED_V1,
    CheckpointSpec,
    ContractError,
    check_checkpoint,
    get_contract,
)
from stratos.controllers.base import Controller, register_controller


class PPOController(Controller):
    """Deterministic action of a trained SB3 policy."""

    def __init__(self, model: Any, track: str, source: str, spec: Any = None) -> None:
        self.model, self.track, self.name = model, track, "ppo"
        self._source, self._spec = source, spec

    def act(self, obs, info):
        action, _ = self.model.predict(obs, deterministic=True)
        return int(action)

    def describe(self) -> Dict[str, Any]:
        return {**super().describe(), "checkpoint": self._source,
                "architecture": self._spec.architecture if self._spec else "legacy",
                "trained_on": dict(self._spec.engine) if self._spec else {}}


def _load(path: str) -> Any:
    try:
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise ImportError('PPO needs the RL extra: pip install "stratos-fdir[rl]"') from exc
    return PPO.load(path, device="cpu")


@register_controller("ppo")
def load_ppo(path: str) -> PPOController:
    """Load a checkpoint and check it against the contract it declares."""
    spec = CheckpointSpec.load(path)
    model = _load(path)
    contract = get_contract(spec.track if spec else "telemetry")
    check_checkpoint(spec, contract, obs_shape=model.observation_space.shape,
                     n_actions=int(model.action_space.n), source=str(path))
    return PPOController(model, contract.track, str(path), spec)


@register_controller("ppo_legacy", track="privileged")
def load_legacy_ppo(path: str) -> PPOController:
    """
    Load a checkpoint of the original STRATOS code.

    Those policies read the 13 privileged fields and have seven actions, which
    are IDs 0-6 of action_v1. They run on the privileged track only.
    """
    model = _load(path)
    shape, n = tuple(model.observation_space.shape), int(model.action_space.n)
    if shape != (PRIVILEGED_V1.dim,) or n != 7:
        raise ContractError(
            f"{path} is not an original STRATOS checkpoint: it has observation shape "
            f"{shape} and {n} actions, expected ({PRIVILEGED_V1.dim},) and 7"
        )
    return PPOController(model, "privileged", str(path))
