"""Turns a manifest and a seed into one configured environment."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict

import numpy as np

from stratos.environment.custom_faults import CUSTOM_FAULTS
from stratos.environment.fault_injection import (
    SCENARIO_STREAM,
    FaultInjector,
    FaultSchedule,
    FaultType,
    RadiationProfile,
    ScheduledFault,
    fault_named,
    get_profile,
)
from stratos.environment.gym_env import StratosGymEnv
from stratos.environment.state_model import SubsystemState
from stratos.runner.manifest import Manifest


def _concurrent_faults(manifest: Manifest, rng: np.random.Generator) -> list[ScheduledFault]:
    low, high = manifest.scenario.concurrent or (1, 1)
    types = sorted(manifest.scenario.fault_types)
    chosen = rng.choice(types, size=int(rng.integers(low, high + 1)), replace=False)
    horizon = manifest.engine.max_steps
    onset = int(rng.integers(1, max(2, horizon // 4)))
    return [
        ScheduledFault(min(onset + int(rng.integers(10)), horizon), fault_named(str(name)),
                       int(rng.integers(1, 4)), int(rng.integers(2**31 - 1)))
        for name in chosen
    ]


def _initial_state(manifest: Manifest, rng: np.random.Generator) -> SubsystemState:
    state = SubsystemState()
    if manifest.scenario.random_start:
        battery, heat = float(rng.uniform(0.6, 1.0)), float(rng.uniform(0.2, 0.5))
        state = replace(
            state, battery_level=battery, battery_soc=battery, temperature=heat,
            cpu_temperature=heat, power_temperature=float(rng.uniform(0.2, 0.4)),
            memory_integrity=float(rng.uniform(0.85, 1.0)), cpu_load=float(rng.uniform(0.2, 0.5)),
        )
    given = manifest.scenario.initial
    # The simulator keeps two batteries and two CPU temperatures (see the
    # physics docs); a manifest sets both to the same value.
    changes: Dict[str, Any] = {}
    if given.battery is not None:
        changes.update(battery_level=given.battery, battery_soc=given.battery)
    if given.temperature is not None:
        changes.update(temperature=given.temperature, cpu_temperature=given.temperature)
    if given.memory is not None:
        changes["memory_integrity"] = given.memory
    if given.cpu_load is not None:
        changes["cpu_load"] = given.cpu_load
    return replace(state, **changes)


def build_env(manifest: Manifest, seed: int, track: str = "telemetry") -> StratosGymEnv:
    """The episode's environment. It depends on the manifest and seed only."""
    scenario, engine = manifest.scenario, manifest.engine
    options: Dict[str, Any] = dict(reward_version=manifest.reward, physics=engine.resolved(), track=track,
                                   diagnosis_noise=scenario.diagnosis_noise)
    if scenario.mission:
        from stratos.tasks import get_task
        task = get_task(scenario.mission)
        env = task.build_gym_env(seed, **options)
        injector = env.core.injector
        if injector is not None and scenario.schedule == "external":
            injector.schedule = FaultSchedule.generate(injector.profile, seed, task.max_steps)
        env.core.diagnosis_model = scenario.diagnosis_model
        return env

    rng = np.random.default_rng([seed, SCENARIO_STREAM])
    if scenario.radiation == "none":
        profile = RadiationProfile.quiet()
    elif isinstance(scenario.radiation, str):
        profile = get_profile(scenario.radiation, profile_set=engine.profile_set)
    else:
        # The intensity sets the sensor noise. The number of faults comes from
        # ``concurrent`` and their size from the high profile.
        intensity = float(rng.uniform(*scenario.radiation))
        profile = replace(get_profile("high", profile_set=engine.profile_set),
                          radiation_intensity=intensity, p_seu=intensity,
                          p_latchup=intensity, p_telemetry=intensity)

    schedule = None
    if scenario.schedule == "external":
        if scenario.concurrent:
            events = _concurrent_faults(manifest, rng)
        else:
            events = list(FaultSchedule.generate(
                profile, seed, engine.max_steps, (fault_named(f) for f in scenario.fault_types)).events)
        placed = {(i.step, i.fault) for i in scenario.injections}
        events = [e for e in events if (e.step, e.fault_type.value) not in placed]
        events += [ScheduledFault(i.step, fault_named(i.fault), i.severity, int(rng.integers(2**31 - 1)))
                   for i in scenario.injections]
        schedule = FaultSchedule(tuple(sorted(events, key=lambda e: (e.step, e.fault_type.value))))
    left_out = {f for f in FaultType if f.value not in scenario.fault_types} - {FaultType.TELEMETRY_CORRUPTION}
    used = dict.fromkeys([*scenario.fault_types, *(i.fault for i in scenario.injections)])
    env = StratosGymEnv(
        fault_injector=FaultInjector(
            profile, schedule=schedule, holdout_faults=left_out, training_mode=bool(left_out),
            custom_faults=[CUSTOM_FAULTS[f] for f in used if f in CUSTOM_FAULTS]),
        initial_state=_initial_state(manifest, rng), max_steps=engine.max_steps, seed=seed, **options,
    )
    env.core.diagnosis_model = scenario.diagnosis_model
    return env
