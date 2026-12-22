"""
Versioned observation and action contracts.

Every environment, controller, dataset and checkpoint refers to these names.
A checkpoint trained on one contract is rejected by an environment that uses
another: fields are never padded, reordered or reinterpreted.
"""

from __future__ import annotations

import enum
import json
import operator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


class ContractError(ValueError):
    """An observation, action or checkpoint does not match its contract."""


class InvalidActionError(ContractError):
    """An action is not part of the action contract."""


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

ACTION_CONTRACT = "action_v1"

ACTION_NAMES: tuple[str, ...] = (
    "no_action",
    "reset",
    "memory_scrub",
    "load_shedding",
    "power_cycle",
    "thermal_throttle",
    "isolate",
    "diagnose",
)

COMMAND_TO_ACTION: dict[str, int] = {name: i for i, name in enumerate(ACTION_NAMES)}
Action = enum.IntEnum("Action", {name.upper(): i for i, name in enumerate(ACTION_NAMES)})  # type: ignore[misc]


def validate_action(action: Any) -> int:
    """Return the action ID, or raise. Never falls back to another action."""
    if isinstance(action, str):
        key = action.strip().lower()
        if key not in COMMAND_TO_ACTION:
            raise InvalidActionError(
                f"Unknown command {action!r}. Valid commands: {', '.join(ACTION_NAMES)}"
            )
        return COMMAND_TO_ACTION[key]
    try:
        if isinstance(action, (bool, np.bool_)):
            raise TypeError
        index = operator.index(action)
    except TypeError:
        raise InvalidActionError(
            f"Action must be an integer ID or a command name, got {action!r}"
        ) from None
    if not 0 <= index < len(ACTION_NAMES):
        raise InvalidActionError(
            f"Action {index} is outside {ACTION_CONTRACT} (0-{len(ACTION_NAMES) - 1})"
        )
    return index


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ObsField:
    name: str
    low: float
    high: float
    description: str


@dataclass(frozen=True)
class ObservationContract:
    """An ordered, named observation layout. All fields are dimensionless."""

    name: str
    track: str
    fields: tuple[ObsField, ...]

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.fields)

    @property
    def dim(self) -> int:
        return len(self.fields)

    @property
    def low(self) -> np.ndarray:
        return np.array([f.low for f in self.fields], dtype=np.float32)

    @property
    def high(self) -> np.ndarray:
        return np.array([f.high for f in self.fields], dtype=np.float32)

    def index(self, name: str) -> int:
        return self.names.index(name)

    def validate(self, obs: Any) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.shape != (self.dim,):
            raise ContractError(
                f"{self.name} expects shape ({self.dim},), got {arr.shape}. "
                f"Fields: {', '.join(self.names)}"
            )
        if not np.isfinite(arr).all():
            raise ContractError(f"{self.name} observation contains NaN or infinity")
        return arr

    def as_dict(self, obs: Any) -> dict[str, float]:
        return {n: float(v) for n, v in zip(self.names, self.validate(obs))}


_SENSORS = (
    ObsField("voltage", 0.0, 1.0, "Bus voltage, fraction of full scale"),
    ObsField("current_draw", 0.0, 1.0, "Load current, fraction of full scale"),
    ObsField("battery_soc", 0.0, 1.0, "Battery state of charge"),
    ObsField("cpu_temperature", 0.0, 1.0, "CPU temperature, 1 = critical"),
    ObsField("power_temperature", 0.0, 1.0, "Power regulator temperature, 1 = critical"),
    ObsField("memory_integrity", 0.0, 1.0, "Memory integrity, 1 = intact"),
    ObsField("cpu_load", 0.0, 1.0, "Processor utilisation"),
)

OBS_V1 = ObservationContract(
    name="obs_v1",
    track="telemetry",
    fields=_SENSORS + (
        ObsField("battery_delta", -1.0, 1.0, "battery_soc(t) - battery_soc(t-1)"),
        ObsField("thermal_gradient", -1.0, 1.0, "cpu_temperature - power_temperature"),
        ObsField("memory_drift", 0.0, 1.0, "Standard deviation of memory_integrity over 5 steps"),
        ObsField("episode_progress", 0.0, 1.0, "step / max_steps"),
    ),
)

# The 13-field layout of the original STRATOS research code. It contains the
# true fault flags, so results are never mixed with telemetry results.
PRIVILEGED_V1 = ObservationContract(
    name="privileged_v1",
    track="privileged",
    fields=_SENSORS + (
        ObsField("seu_flag", 0.0, 1.0, "True single-event-upset flag"),
        ObsField("latchup_flag", 0.0, 1.0, "True latch-up flag"),
        ObsField("thermal_fault_flag", 0.0, 1.0, "True thermal fault flag"),
        ObsField("memory_fault_flag", 0.0, 1.0, "True memory fault flag"),
        ObsField("power_fault_flag", 0.0, 1.0, "True power fault flag"),
        ObsField("recent_fault_count", 0.0, 1.0, "Steps with a fault in the last 10, divided by 10"),
    ),
)

CONTRACTS: dict[str, ObservationContract] = {
    c.track: c for c in (OBS_V1, PRIVILEGED_V1)
}


def get_contract(track: str) -> ObservationContract:
    try:
        return CONTRACTS[track]
    except KeyError:
        raise ContractError(
            f"Unknown observation track {track!r}. Choose from: {', '.join(CONTRACTS)}"
        ) from None


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CheckpointSpec:
    """What a trained controller expects. Saved next to the weights as JSON."""

    obs_contract: str
    track: str
    obs_dim: int
    action_contract: str
    n_actions: int
    architecture: str
    engine: Mapping[str, Any] = field(default_factory=dict)
    reward_version: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    @staticmethod
    def path_for(checkpoint: str | Path) -> Path:
        return Path(str(checkpoint).removesuffix(".zip") + ".contract.json")

    def save(self, checkpoint: str | Path) -> Path:
        path = self.path_for(checkpoint)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, checkpoint: str | Path) -> "CheckpointSpec | None":
        path = cls.path_for(checkpoint)
        if not path.exists():
            return None
        try:
            return cls(**json.loads(path.read_text(encoding="utf-8")))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ContractError(f"{path} is not a valid checkpoint contract: {exc}") from exc


def check_checkpoint(
    spec: CheckpointSpec | None,
    contract: ObservationContract,
    *,
    obs_shape: Sequence[int],
    n_actions: int,
    source: str = "checkpoint",
) -> None:
    """
    Raise ContractError unless a checkpoint can drive an environment that uses
    ``contract``. Shapes read from the weights are checked as well as the
    declared contract, so a wrong declaration does not pass.
    """
    if tuple(obs_shape) != (contract.dim,):
        hint = ""
        if tuple(obs_shape) == (PRIVILEGED_V1.dim,):
            hint = (
                " It has the 13-field layout of the original STRATOS code, where "
                "position 8 is a latch-up flag; in obs_v1 position 8 is the thermal "
                "gradient. Evaluate it with track='privileged' or retrain it."
            )
        raise ContractError(
            f"{source} expects observations of shape {tuple(obs_shape)}, but "
            f"{contract.name} has {contract.dim} fields.{hint}"
        )
    if spec is None:
        raise ContractError(
            f"{source} has no .contract.json file, so the meaning of its inputs is "
            "unknown. Retrain it with training/train_ppo.py, or use "
            "load_legacy_ppo() for the original STRATOS checkpoints."
        )
    problems = []
    if spec.obs_contract != contract.name:
        problems.append(f"observation contract {spec.obs_contract} != {contract.name}")
    if spec.track != contract.track:
        problems.append(f"track {spec.track} != {contract.track}")
    if spec.action_contract != ACTION_CONTRACT:
        problems.append(f"action contract {spec.action_contract} != {ACTION_CONTRACT}")
    if spec.obs_dim != contract.dim:
        problems.append(f"declared obs_dim {spec.obs_dim} != {contract.dim}")
    if spec.n_actions != n_actions or n_actions != len(ACTION_NAMES):
        problems.append(f"{n_actions} actions, expected {len(ACTION_NAMES)}")
    if problems:
        raise ContractError(f"{source} is incompatible: " + "; ".join(problems))
