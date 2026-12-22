"""
Noisy diagnosis.

DIAGNOSE returns a report about the most severe active fault. Each field of
the report is corrupted independently with probability ``noise``, so a
controller has to weigh it against the telemetry. The truth, and which fields
were corrupted, go to the audit log only.

What counts as active depends on StratosEnv.diagnosis_model:
  damage_v2   a fault whose damage is still out of range (the rules that also
              score recovery), or whose flag is raised
  flags_v1    only a fault whose flag is raised. Most flags last one step, so
              a report one step later says "none" although the damage remains.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Dict, Mapping

import numpy as np

from .fault_injection import FaultType
from .state_model import SubsystemState

DEFAULT_DIAGNOSIS_NOISE = 0.20

# Priority order when several active faults have the same severity.
_FAULTS = (
    ("power",   FaultType.POWER_FAULT,       "power_fault_flag"),
    ("thermal", FaultType.THERMAL_RUNAWAY,   "thermal_fault_flag"),
    ("latchup", FaultType.LATCH_UP,          "latchup_flag"),
    ("memory",  FaultType.MEMORY_CORRUPTION, "memory_fault_flag"),
    ("seu",     FaultType.SEU,               "seu_flag"),
)
FAULT_CLASSES = ("none", "seu", "latchup", "thermal", "memory", "power")
SUBSYSTEMS = {
    "none": "none", "seu": "processing", "latchup": "power",
    "thermal": "thermal", "memory": "memory", "power": "power",
}
TRENDS = ("falling", "steady", "rising")
_CLEAN_MASS = 0.9    # probability an uncorrupted report gives the active faults


def active_faults(state: SubsystemState, severity: Mapping[FaultType, int],
                  damage: Mapping[FaultType, int] = MappingProxyType({})) -> Dict[str, int]:
    """Active fault names with severity, most severe first."""
    found = {n: max(1, int(severity.get(t, 1)) if getattr(state, flag) else 0, damage.get(t, 0))
             for n, t, flag in _FAULTS if getattr(state, flag) or t in damage}
    return dict(sorted(found.items(), key=lambda kv: -kv[1]))


def build_report(
    state: SubsystemState,
    severity: Mapping[FaultType, int],
    previous_cpu_temperature: float,
    noise: float,
    rng: np.random.Generator,
    damage: Mapping[FaultType, int] = MappingProxyType({}),
) -> dict:
    """Return {"report": public fields, "truth": audit fields}."""
    active = active_faults(state, severity, damage)
    fault = next(iter(active), "none")

    weights = active or {"none": 1}
    total = sum(weights.values())
    rest = (1.0 - _CLEAN_MASS) / (len(FAULT_CLASSES) - len(weights))
    probabilities = {
        c: _CLEAN_MASS * weights[c] / total if c in weights else rest for c in FAULT_CLASSES
    }
    delta = state.cpu_temperature - previous_cpu_temperature
    report: Dict[str, Any] = {
        "subsystem": SUBSYSTEMS[fault],
        "temperature": float(state.cpu_temperature),
        "trend": TRENDS[1 + int(np.sign(delta)) * (abs(delta) > 0.005)],
        "confidence": max(probabilities.values()),
        "fault_probabilities": probabilities,
    }

    corrupted = [name for name in report if rng.random() < noise]
    for name in corrupted:
        if name == "subsystem":
            others = sorted(set(SUBSYSTEMS.values()) - {report[name]})
            report[name] = str(rng.choice(others))
        elif name == "trend":
            report[name] = str(rng.choice([t for t in TRENDS if t != report[name]]))
        elif name == "temperature":
            report[name] = float(np.clip(report[name] + rng.normal(0.0, 0.15), 0.0, 1.0))
        elif name == "confidence":
            report[name] = float(rng.random())
        else:
            draw = rng.dirichlet(np.ones(len(FAULT_CLASSES)))
            report[name] = {c: float(v) for c, v in zip(FAULT_CLASSES, draw)}

    probs = report["fault_probabilities"]
    report["top_fault"] = max(probs, key=probs.__getitem__)
    return {
        "report": report,
        "truth": {"fault": fault, "severity": active.get(fault, 0), "corrupted": corrupted},
    }
