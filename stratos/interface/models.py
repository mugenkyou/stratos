"""OpenEnv message types, generated from the shared contracts."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from openenv.core import Action as _Action
from openenv.core import Observation as _Observation
from openenv.core import State as _State
from pydantic import Field, create_model

from stratos.contracts import ACTION_NAMES, OBS_V1

Command = Literal[ACTION_NAMES]  # type: ignore[valid-type]


class StratosAction(_Action):
    """One recovery command. Unknown commands fail validation."""

    command: Command


class _ObservationBase(_Observation):
    """obs_v1 telemetry plus the reply to a diagnose command."""

    diagnosis: Optional[Dict[str, Any]] = None
    terminated: bool = False
    truncated: bool = False


StratosObservation = create_model(  # type: ignore[call-overload]
    "StratosObservation",
    __base__=_ObservationBase,
    **{f.name: (float, Field(ge=f.low, le=f.high, description=f.description)) for f in OBS_V1.fields},
)


class StratosState(_State):
    """Public episode state. The true simulator state is never exposed."""

    max_steps: int = 0
    done: bool = False
    contracts: Dict[str, str] = Field(default_factory=dict)
