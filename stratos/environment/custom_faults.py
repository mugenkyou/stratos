"""
Fault models added from outside the simulator.

The five built-in faults are fixed. A Fault subclass adds another one without
changing them: it draws its own random numbers, so the built-in faults of an
episode stay the same whether or not a custom fault is enabled.
"""

from __future__ import annotations

import zlib
from dataclasses import fields
from typing import Dict, Tuple

import numpy as np

from .state_model import SubsystemState, _clamp

_FLAGS = {"SEU": "seu_flag", "LATCH_UP": "latchup_flag", "THERMAL_RUNAWAY": "thermal_fault_flag",
          "MEMORY_CORRUPTION": "memory_fault_flag", "POWER_FAULT": "power_fault_flag"}
STATE_VARIABLES = tuple(f.name for f in fields(SubsystemState)
                        if f.name not in _FLAGS.values() and f.name != "recent_fault_count")


class Fault:
    """
    Subclass this and decorate it with ``@register_fault("NAME")``.

    subsystem   label used in the logs
    recovery    how recovery is judged: tuples of (variable, direction, limit,
                tolerance). Direction +1 means the variable must climb back to
                its value before the fault, or to limit if that is lower; -1
                means it must fall back.
    looks_like  built-in fault whose flag this one raises. It then shares that
                flag's physics and its class in a diagnosis report. None raises
                no flag, so diagnose cannot see the fault.
    """

    name: str = ""
    subsystem: str = "custom"
    recovery: Tuple[Tuple[str, int, float, float], ...] = ()
    looks_like: "str | None" = None

    def probability(self, state: SubsystemState, profile) -> float:
        """Chance of firing in one step. profile is the RadiationProfile."""
        raise NotImplementedError

    def apply(self, state: SubsystemState, severity: int, rng: np.random.Generator) -> float:
        """
        Change continuous variables of ``state`` in place and return the size
        of the fault. severity is 1 to 3. Use only ``rng`` for randomness.
        """
        raise NotImplementedError

    # The attributes below let a Fault stand wherever a FaultType does.

    @property
    def value(self) -> str:
        return self.name

    @property
    def stream(self) -> int:
        """Random stream of this fault, stable between Python sessions."""
        return zlib.crc32(self.name.encode())

    def fire(self, state: SubsystemState, severity: int, rng: np.random.Generator) -> float:
        magnitude = float(self.apply(state, severity, rng))
        for name in STATE_VARIABLES:
            value = float(getattr(state, name))
            if not np.isfinite(value):
                raise ValueError(f"fault {self.name} set {name} to {value}")
            setattr(state, name, _clamp(value))
        if self.looks_like:
            setattr(state, _FLAGS[self.looks_like], 1)
        return magnitude

    def __reduce__(self):    # one object per name, also after copying or pickling
        return (_lookup, (self.name,))


def _lookup(name: str) -> "Fault":
    return CUSTOM_FAULTS[name]


CUSTOM_FAULTS: Dict[str, Fault] = {}


def register_fault(name: str):
    """Class decorator that makes a Fault available to manifests by name."""
    def decorator(cls):
        if name in _FLAGS or name == "TELEMETRY_CORRUPTION":
            raise ValueError(f"{name} is a built-in fault")
        if name in CUSTOM_FAULTS and type(CUSTOM_FAULTS[name]) is not cls:
            raise ValueError(f"Fault {name!r} is already registered")
        if not (isinstance(cls, type) and issubclass(cls, Fault)):
            raise TypeError("register_fault needs a subclass of Fault")
        if not cls.recovery:
            raise ValueError(f"fault {name} needs recovery rules, or its outcome cannot be measured")
        for rule in cls.recovery:
            if len(rule) != 4 or rule[0] not in STATE_VARIABLES or rule[1] not in (-1, 1):
                raise ValueError(f"fault {name}: invalid recovery rule {rule}; variables are "
                                 f"{', '.join(STATE_VARIABLES)}")
        if cls.looks_like is not None and cls.looks_like not in _FLAGS:
            raise ValueError(f"fault {name}: looks_like must be one of {', '.join(_FLAGS)}")
        cls.name = name
        CUSTOM_FAULTS[name] = cls()
        return cls
    return decorator


# How recovery is judged. Used to score a run and to decide what a diagnosis can see.
STABLE_STEPS = 5

# fault -> (variable, direction, operating limit, tolerance)
#   direction +1: recovered when value >= min(before, limit) - tolerance
#   direction -1: recovered when value <= max(before, limit) + tolerance
# Tolerances cover the physics noise (0.01 on temperature and voltage). Charge
# lost from battery_level is left out: the simulator never recharges it.
RECOVERY_RULES: Dict[str, tuple] = {
    "SEU": (("cpu_health", +1, 1.0, 0.005), ("memory_integrity", +1, 1.0, 0.005)),
    "LATCH_UP": (("temperature", -1, 0.0, 0.005), ("current_draw", -1, 0.45, 0.02)),
    "THERMAL_RUNAWAY": (("cpu_temperature", -1, 0.60, 0.03),),
    "MEMORY_CORRUPTION": (("memory_integrity", +1, 1.0, 0.005),),
    "POWER_FAULT": (("voltage", +1, 1.0, 0.03), ("voltage", -1, 0.85, 0.03),
                    ("battery_soc", +1, 1.0, 0.01)),
}


def recovery_rules(fault: str) -> tuple:
    return RECOVERY_RULES.get(fault) or CUSTOM_FAULTS[fault].recovery


def in_range(rule: tuple, before: float, now):
    """Is a damaged variable back in range? before is its value ahead of the fault."""
    _, direction, limit, tolerance = rule
    if direction > 0:
        return now >= min(before, limit) - tolerance
    return now <= max(before, limit) + tolerance
