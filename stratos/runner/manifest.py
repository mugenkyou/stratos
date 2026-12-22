"""
The run manifest: every setting that affects a result, validated.

Load one with Manifest.load("run.yaml"). An unknown key is an error, so a typo
cannot silently fall back to a default.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields, replace
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from stratos import __version__
from stratos.contracts import ACTION_CONTRACT, OBS_V1
from stratos.environment.diagnosis import DEFAULT_DIAGNOSIS_NOISE
from stratos.environment.fault_injection import (
    DEFAULT_PROFILE_SET,
    PROFILE_SETS,
    STATE_FAULTS,
    FaultType,
    fault_named,
)
from stratos.environment.state_model import PhysicsConfig, resolve_physics
from stratos.rewards import resolve_version

CONTRACT = f"{OBS_V1.name}/{ACTION_CONTRACT}"
MAX_EPISODE_STEPS = 100_000
MAX_EPISODES = 100_000
_SECRET_KEYS = {"api_key", "key", "token", "secret", "password", "authorization"}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _fault(name: str) -> str:
    return fault_named(name).value


class Engine(_Model):
    """physics replaces single coefficients of the preset, e.g. {solar_charge: 0.1}."""

    preset: str = "default_v1"
    physics: Dict[str, float] = Field(default_factory=dict)
    max_steps: int = Field(1000, ge=1, le=MAX_EPISODE_STEPS)
    profile_set: str = DEFAULT_PROFILE_SET

    @field_validator("preset")
    @classmethod
    def _preset(cls, v):
        return resolve_physics(v).name

    @field_validator("profile_set")
    @classmethod
    def _profile_set(cls, v):
        if v not in PROFILE_SETS:
            raise ValueError(f"unknown profile set {v!r}; choose from {', '.join(PROFILE_SETS)}")
        return v

    @model_validator(mode="after")
    def _physics(self):
        known = {f.name for f in fields(PhysicsConfig)} - {"name"}
        if self.physics.keys() - known:
            raise ValueError(f"unknown physics coefficients {sorted(self.physics.keys() - known)}; "
                             f"choose from {', '.join(sorted(known))}")
        self.resolved()
        return self

    def resolved(self) -> PhysicsConfig:
        preset = resolve_physics(self.preset)
        return replace(preset, name=f"{preset.name}+custom", **self.physics) if self.physics else preset


class Injection(_Model):
    """One fault placed by hand."""

    step: int = Field(ge=1)
    fault: str
    severity: int = Field(1, ge=1, le=3)

    _check = field_validator("fault")(_fault)


class Initial(_Model):
    """Starting state. Unset fields keep the simulator's nominal value."""

    battery: Optional[float] = Field(None, ge=0.11, le=1.0)
    temperature: Optional[float] = Field(None, ge=0.0, le=0.89)
    memory: Optional[float] = Field(None, ge=0.0, le=1.0)
    cpu_load: Optional[float] = Field(None, ge=0.0, le=1.0)


class Scenario(_Model):
    """
    Where faults come from:
      schedule "external" (default)  drawn before the episode from the seed, so
                                     every controller meets the same events
      schedule "state_dependent"     drawn as the state evolves; a controller's
                                     actions then change the faults it meets,
                                     so runs are not paired

    With concurrent=[a, b], each episode has a to b different faults that start
    within ten steps of each other instead of faults at the profile's rates.
    """

    track: str = "custom"
    mission: Optional[str] = None
    radiation: Union[str, Tuple[float, float]] = "medium"
    schedule: Literal["external", "state_dependent"] = "external"
    concurrent: Optional[Tuple[int, int]] = None
    fault_types: List[str] = Field(default_factory=lambda: [f.value for f in STATE_FAULTS])
    injections: List[Injection] = Field(default_factory=list)
    initial: Initial = Field(default_factory=Initial)
    random_start: bool = False
    diagnosis_noise: float = Field(DEFAULT_DIAGNOSIS_NOISE, ge=0.0, le=1.0)
    diagnosis_model: Literal["damage_v2", "flags_v1"] = "damage_v2"    # see stratos.environment.diagnosis

    @field_validator("mission")
    @classmethod
    def _mission(cls, v):
        from stratos.tasks import available_task_names
        if v is not None and v not in available_task_names():
            raise ValueError(f"unknown mission {v!r}; choose from {', '.join(available_task_names())}")
        return v

    @field_validator("fault_types")
    @classmethod
    def _faults(cls, v):
        return [_fault(f) for f in v]

    @field_validator("radiation")
    @classmethod
    def _radiation(cls, v):
        if isinstance(v, str):
            names = ("none", *PROFILE_SETS[DEFAULT_PROFILE_SET])
            if v not in names:
                raise ValueError(f"unknown radiation profile {v!r}; choose from {', '.join(names)}")
        elif not 0.0 <= v[0] <= v[1] <= 1.0:
            raise ValueError("a radiation range must satisfy 0 <= low <= high <= 1")
        return v

    @model_validator(mode="after")
    def _consistent(self):
        if self.concurrent is not None:
            low, high = self.concurrent
            if not 1 <= low <= high <= len(self.fault_types):
                raise ValueError(f"concurrent must be within 1 to {len(self.fault_types)}")
        elif not isinstance(self.radiation, str):
            raise ValueError("a radiation range needs concurrent: it has no fault rates of its own")
        if self.schedule == "state_dependent" and (self.concurrent or self.injections):
            raise ValueError("concurrent and injections need an external schedule")
        if self.mission and (self.concurrent or self.random_start or self.initial.model_dump(exclude_none=True)):
            raise ValueError("a mission defines its own faults and starting state")
        return self


class Seeds(_Model):
    start: int = Field(ge=0)
    count: int = Field(ge=1, le=MAX_EPISODES)


class ControllerSpec(_Model):
    """spec is "name" or "name:path"; id is the label used in results."""

    spec: str
    id: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _defaults(self):
        self.id = self.id or self.spec.partition(":")[0]
        if not self.id.replace("_", "").replace("-", "").replace(".", "").isalnum():
            raise ValueError(f"controller id {self.id!r} may use letters, digits, '_', '-' and '.'")
        secret = _SECRET_KEYS & {k.lower() for k in self.params}
        if secret:
            raise ValueError(
                f"{', '.join(sorted(secret))}: do not put secrets in a manifest; "
                "name an environment variable with api_key_env instead")
        return self


class Runtime(_Model):
    """Settings that do not change results."""

    workers: int = Field(1, ge=1, le=64)
    episode_timeout_s: float = Field(3600.0, gt=0)


class Manifest(_Model):
    name: str = "run"
    stratos: str = __version__
    contract: str = CONTRACT
    engine: Engine = Field(default_factory=Engine)
    scenario: Scenario = Field(default_factory=Scenario)
    reward: str = "v2"
    seeds: Union[Seeds, List[int]] = Field(default_factory=lambda: Seeds(start=0, count=10))
    controllers: List[ControllerSpec] = Field(min_length=1)
    metrics: List[str] = Field(default_factory=lambda: list(DEFAULT_METRICS))
    reference: Optional[str] = None
    runtime: Runtime = Field(default_factory=Runtime)

    @field_validator("contract")
    @classmethod
    def _contract(cls, v):
        if v != CONTRACT:
            raise ValueError(f"this version implements {CONTRACT}, not {v}")
        return v

    @field_validator("reward")
    @classmethod
    def _reward(cls, v):
        return resolve_version(v)

    @field_validator("controllers", mode="before")
    @classmethod
    def _controllers(cls, v):
        return [{"spec": c} if isinstance(c, str) else c for c in v]

    @field_validator("metrics")
    @classmethod
    def _metrics(cls, v):
        from stratos.metrics import METRICS
        unknown = [m for m in v if m not in METRICS]
        if unknown:
            raise ValueError(f"unknown metrics {unknown}; choose from {', '.join(METRICS)}")
        return v

    @model_validator(mode="after")
    def _consistent(self):
        ids = [c.id for c in self.controllers]
        if len(set(ids)) != len(ids):
            raise ValueError(f"controller ids must be unique, got {ids}")
        if self.reference is not None and self.reference not in ids:
            raise ValueError(f"reference {self.reference!r} is not one of {ids}")
        if len(set(self.seed_list)) != len(self.seed_list) or min(self.seed_list, default=0) < 0:
            raise ValueError("seeds must be unique and not negative")
        if not self.seed_list or len(self.seed_list) * len(ids) > MAX_EPISODES:
            raise ValueError(f"a run needs 1 to {MAX_EPISODES} episodes")
        return self

    @property
    def seed_list(self) -> List[int]:
        if isinstance(self.seeds, Seeds):
            return list(range(self.seeds.start, self.seeds.start + self.seeds.count))
        return list(self.seeds)

    @property
    def fingerprint(self) -> str:
        """Hash of everything that can change a result."""
        data = self.model_dump(mode="json", exclude={"name", "runtime"})
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]

    @classmethod
    def of_run(cls, meta: Dict[str, Any]) -> "Manifest":
        """The manifest in a run.json. Runs older than diagnosis_model used flags_v1."""
        stored = meta["manifest"]
        return cls(**{**stored, "scenario": {"diagnosis_model": "flags_v1", **stored["scenario"]}})

    @classmethod
    def load(cls, path: "str | Path") -> "Manifest":
        text = Path(path).read_text(encoding="utf-8")
        if str(path).endswith(".json"):
            data = json.loads(text)
        else:
            import yaml
            data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ValueError(f"{path} must contain a mapping")
        return cls(**data)


DEFAULT_METRICS: Tuple[str, ...] = (
    "recovery_rate", "steps_to_recovery", "survival", "min_battery", "unsafe_action_rate",
    "diagnoses", "unnecessary_diagnoses", "decision_latency_ms", "total_reward",
)

__all__ = ["CONTRACT", "ControllerSpec", "Engine", "Initial", "Injection", "Manifest",
           "Runtime", "Scenario", "Seeds", "FaultType"]
