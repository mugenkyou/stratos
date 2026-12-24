"""Sections III-A/C and IV-B. Hidden simulator state never enters policy inputs."""

from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from stratos.contracts import ACTION_NAMES, OBS_V1, validate_action
from stratos.environment.actions import ACTION_COSTS, ActionProcessor, ActionType
from stratos.environment.diagnosis import FAULT_CLASSES, build_report
from stratos.environment.fault_injection import FaultInjector, FaultType, RadiationProfile, fault_probabilities
from stratos.environment.observation import TelemetryObserver
from stratos.environment.state_model import (
    CURRENT_DRAW_NOMINAL_RESET,
    StateBounds,
    StateTransition,
    SubsystemState,
    check_failure,
    clamp,
)

KINDS = dict(
    zip(
        FAULT_CLASSES[1:],
        (
            FaultType.SEU,
            FaultType.LATCH_UP,
            FaultType.THERMAL_RUNAWAY,
            FaultType.MEMORY_CORRUPTION,
            FaultType.POWER_FAULT,
        ),
    )
)
FLAGS = dict(zip(KINDS, ("seu_flag", "latchup_flag", "thermal_fault_flag", "memory_fault_flag", "power_fault_flag")))
SEEN = ("seu", "thermal", "memory")
HELD = ("latchup", "power")
REPAIR = {"seu": 1, "latchup": 6, "thermal": 5, "memory": 2, "power": 4}
WEIGHTS = {
    "default": (1.5, 1.0, 0.1, 2.0, 0.05),
    "safety": (1.5, 1.25, 0.1, 2.0, 0.05),
    "recovery": (1.5, 1.0, 0.1, 2.5, 0.05),
    "cost": (1.5, 1.0, 0.1, 2.0, 0.0625),
}
GAMMA = 0.99
SEEDS = (42, 43, 44)


@dataclass(frozen=True)
class View:
    obs: tuple[float, ...]
    history: tuple[tuple[tuple[float, ...], int], ...]
    report: dict[str, Any] | None


def penalties(s: SubsystemState, levels: dict[str, int], action: int) -> tuple[bool, bool]:
    contra = (
        (action == 4 and ("thermal" in levels or "power" not in levels))
        or (action == 2 and not ({"memory", "seu"} & levels.keys()))
        or (action == 5 and "thermal" not in levels)
        or (action == 1 and not levels)
    )
    unsafe = (
        contra
        or (action == 2 and "thermal" in levels)
        or (action == 4 and s.battery_soc < 0.25)
        or (action in (1, 6) and s.communication_health < 0.25)
    )
    return contra, unsafe


def reward_terms(
    s: SubsystemState,
    severity: int,
    previous: int,
    latency: float,
    action: int,
    contra: bool,
    healthy: bool,
    failed: bool,
    variant: str = "default",
) -> dict[str, float]:
    """Eq. 1. Levels are post-transition, contraindication and misuse are pre-action."""
    u, f, e, delay, c = WEIGHTS[variant]
    health = (s.cpu_health + s.communication_health + s.memory_integrity + s.battery_soc + 1 - s.cpu_temperature) / 5
    return dict(
        uptime=u * health,
        severity=-f * severity,
        energy=-e * s.current_draw * s.voltage,
        latency=-delay * latency,
        cost=-c * ACTION_COSTS[action],
        escalation=-0.5 * max(0, severity - previous),
        contraindication=-0.8 * contra,
        misuse=-0.5 * (action == 7 and healthy),
        failure=-30.0 * failed,
    )


class PaperEnv:
    """A decision starts after injection. Fork the entire object for same-state candidate rewards."""

    def __init__(
        self,
        seed: int,
        *,
        training: bool = False,
        withheld: bool = False,
        noise: float = 0.2,
        horizon: int = 50,
        history: bool = True,
        diagnosis: bool = True,
        variant: str = "default",
        max_initial: int = 4,
    ):
        if not 0 <= noise <= 1 or horizon < 1 or training and withheld or not 1 <= max_initial <= 4:
            raise ValueError("invalid paper scenario")
        self.seed, self.training, self.withheld = seed, training, withheld
        self.noise, self.horizon, self.variant = noise, horizon, variant
        self.diagnosis = diagnosis
        self.history: deque[tuple[tuple[float, ...], int]] = deque(maxlen=5 if history else 0)
        self.recent: deque[bool] = deque(maxlen=10)
        init, self.hazards, self.physics, self.probes, sensor, self.escalation = (
            np.random.default_rng([seed, i]) for i in range(6)
        )
        self.rho = float(init.uniform(0.1, 0.5))
        soc, temp = float(init.uniform(0.5, 0.95)), float(init.uniform(0.2, 0.9))
        self.state = SubsystemState(battery_soc=soc, battery_level=soc, cpu_temperature=temp, temperature=temp)
        self.initial = dict(soc=soc, temperature=temp, radiation=self.rho)
        self.profile = RadiationProfile(radiation_intensity=self.rho, p_seu=0, p_latchup=0)
        self.injector = FaultInjector(
            replace(RadiationProfile.quiet(), p_telemetry=self.profile.p_telemetry),
            training_mode=training,
            severity_increment_prob=0,
        )
        self.injector.reset(seed)
        self.observer = TelemetryObserver(horizon, self.rho)
        self.observer.reset(sensor)
        self.allowed = tuple(KINDS) if withheld else SEEN
        count = int(init.integers(1, min(max_initial, len(self.allowed)) + 1))
        chosen = list(init.choice(self.allowed, count, replace=False))
        if withheld and not set(chosen).intersection(HELD):
            chosen[0] = init.choice(HELD)
        self.levels: dict[str, int] = {}
        self.previous = self.t = self.age = self.repairs = self.incidents = 0
        self.done = False
        self.last_temp = temp
        self._prepare({str(k): int(init.integers(1, 4)) for k in chosen}, None)

    def _flags(self):
        for k, name in FLAGS.items():
            setattr(self.state, name, int(k in self.levels))

    def _prepare(self, events: dict[str, int], report: dict[str, Any] | None):
        s = self.state
        if self.t:
            probabilities = fault_probabilities(self.profile, s)
            for k, draw in zip(KINDS, self.hazards.random(5)):
                if (
                    k in self.allowed
                    and draw < probabilities[KINDS[k]]
                    and (k in self.levels or len(self.levels.keys() | events.keys()) < 4)
                ):
                    events[k] = self.levels.get(k, 1)
        self.incidents += len(events.keys() - self.levels.keys())
        self.levels.update(events)
        for k, level in events.items():
            self.injector.force(KINDS[k], level)
        self.state, _ = self.injector.sample(s, self.t + 1)
        self.state.battery_soc = clamp(self.state.battery_soc + self.state.battery_level - s.battery_level)
        self.state.battery_level = self.state.battery_soc
        self.state.cpu_temperature = clamp(self.state.cpu_temperature + self.state.temperature - s.temperature)
        self.state.temperature = self.state.cpu_temperature
        self.recent.append(bool(events))
        self.state.recent_fault_count = sum(self.recent) / 10
        self._flags()
        raw = self.state.as_dict()
        noise = self.injector.get_telemetry_noise(self.t)
        if noise:
            for key, channel in zip(
                ("battery_level", "temperature", "cpu_health", "communication_health"),
                ("battery_soc", "cpu_temperature", "cpu_load", "memory_integrity"),
            ):
                raw[channel] = clamp(raw[channel] + noise[key])
        obs = self.observer.observe(raw, self.t)
        self.view = View(tuple(map(float, obs)), tuple(self.history), report)

    @property
    def latent(self):
        raw = self.state.as_dict()
        return tuple(raw[k] for k in (*OBS_V1.names[:7], *FLAGS.values(), "recent_fault_count"))

    def branch_reward(self, action: int) -> float:
        return deepcopy(self).step(action)["reward"]

    def step(self, action: int) -> dict[str, Any]:
        if self.done:
            raise RuntimeError("episode finished")
        a = int(validate_action(action))
        if a == 7 and not self.diagnosis:
            raise ValueError("diagnose is disabled")
        before = dict(self.levels)
        s = self.state
        contra, unsafe = penalties(s, before, a)
        report = None
        if a == 7:
            report = build_report(s, {KINDS[k]: v for k, v in before.items()}, self.last_temp, self.noise, self.probes)[
                "report"
            ]
        self.last_temp = s.cpu_temperature
        self.history.append((self.view.obs, a))
        adjusted, effect = ActionProcessor.apply(ActionType(a), s, self.t + 1)
        if a == 2:
            effect.load_shedding = 0
        new = StateTransition.step(adjusted, rng=self.physics, action_effect=effect)
        if a == 2:
            new.cpu_load = clamp(new.cpu_load + 0.05)
        if a == 4:
            new.current_draw = CURRENT_DRAW_NOMINAL_RESET
        new.temperature = new.cpu_temperature
        new.battery_level = new.battery_soc
        self.state = new
        for k, draw in zip(KINDS, self.escalation.random(5)):
            if k not in before:
                continue
            if REPAIR[k] == a:
                del self.levels[k]
                self.repairs += 1
            elif draw < 0.15:
                self.levels[k] = min(3, before[k] + 1)
        self._flags()
        self.t += 1
        self.age = self.age + 1 if self.levels else 0
        failed, reason = check_failure(new, StateBounds())
        severity = sum(self.levels.values())
        terms = reward_terms(
            new, severity, self.previous, self.age / self.horizon, a, contra, not before, failed, self.variant
        )
        self.previous = severity
        self.done = failed or self.t >= self.horizon
        record = dict(
            step=self.t,
            active=before,
            state=new.as_dict(),
            remaining=dict(self.levels),
            action=ACTION_NAMES[a],
            reward=sum(terms.values()),
            terms=terms,
            unsafe=unsafe,
            contraindicated=contra,
            failed=failed,
            reason=reason,
            report=report,
        )
        if not self.done:
            self._prepare({}, report)
        return record
