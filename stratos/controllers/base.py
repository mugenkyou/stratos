"""The controller interface and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Mapping, Optional

import numpy as np

from stratos.contracts import get_contract


class Controller(ABC):
    """
    Chooses one action per step.

    track declares which observation the controller receives:
      telemetry   obs_v1, the public sensors
      privileged  privileged_v1 with the true fault flags, plus the full
                  simulator state in info["state"]; for reference policies only

    Subclasses implement act(). The returned value may be an action ID or a
    command name; the runner validates it.
    """

    track: str = "telemetry"
    name: str = "controller"

    def reset(self, seed: Optional[int] = None) -> None:
        """Start an episode. All controller randomness must come from this seed."""

    def read(self, obs: np.ndarray) -> Dict[str, float]:
        """The observation by field name, e.g. ``self.read(obs)["battery_soc"]``."""
        return get_contract(self.track).as_dict(obs)

    @abstractmethod
    def act(self, obs: np.ndarray, info: Mapping[str, Any]) -> "int | str":
        """
        obs is laid out as get_contract(self.track). info holds "step" and
        "diagnosis" (the reply to a diagnose action on the previous step, or
        None).
        """

    def describe(self) -> Dict[str, Any]:
        """Identity recorded with a run. Must not contain secrets."""
        return {"name": self.name, "track": self.track,
                "obs_contract": get_contract(self.track).name}

    @property
    def decision(self) -> Dict[str, Any]:
        """Optional details of the last decision (belief, tokens, errors) for the log."""
        return {}


_REGISTRY: Dict[str, Callable[..., Controller]] = {}


def register_controller(name: str, track: str = "telemetry"):
    """Class or factory decorator that makes a controller available by name."""
    get_contract(track)

    def decorator(factory):
        if name in _REGISTRY and _REGISTRY[name] is not factory:
            raise ValueError(f"Controller {name!r} is already registered")
        if isinstance(factory, type):
            factory.name, factory.track = name, track
        _REGISTRY[name] = factory
        return factory

    return decorator


def available_controllers() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))


def make_controller(spec: str, **params: Any) -> Controller:
    """
    Build a controller from "name" or "name:path", where path is the
    checkpoint or model file, e.g. "ppo:runs/models/ppo_medium_seed42".
    """
    name, _, path = spec.partition(":")
    if name not in _REGISTRY:
        from stratos.plugins import load_plugins
        load_plugins()
    if name not in _REGISTRY:
        raise ValueError(f"Unknown controller {name!r}. Available: {', '.join(available_controllers())}")
    if path:
        params = {"path": path, **params}
    return _REGISTRY[name](**params)
