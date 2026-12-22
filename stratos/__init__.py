"""
STRATOS: a research simulator and benchmark for spacecraft fault recovery.

    import stratos as st

    run = st.compare(["heuristic", "random"], radiation="storm", episodes=5)
    print(st.table(run))
"""

from __future__ import annotations

import importlib

import gymnasium as _gym

__version__ = "0.5.0"

# Public name -> module that defines it. Loaded on first use, so `import
# stratos` stays quick and does not need any optional package.
_PUBLIC = {
    "Action": "stratos.contracts",
    "Controller": "stratos.controllers.base",
    "Fault": "stratos.environment.custom_faults",
    "Manifest": "stratos.runner",
    "Run": "stratos.store",
    "compare": "stratos.api",
    "load_run": "stratos.api",
    "make_controller": "stratos.controllers",
    "register_controller": "stratos.controllers.base",
    "register_fault": "stratos.environment.custom_faults",
    "register_metric": "stratos.metrics",
    "register_mission": "stratos.tasks",
    "register_preset": "stratos.environment.state_model",
    "register_reward": "stratos.rewards",
    "results": "stratos.api",
    "run": "stratos.api",
    "table": "stratos.api",
}
__all__ = ["__version__", *_PUBLIC]


def __getattr__(name: str):
    if name not in _PUBLIC:
        raise AttributeError(f"module 'stratos' has no attribute {name!r}")
    value = getattr(importlib.import_module(_PUBLIC[name]), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted({*globals(), *_PUBLIC})


for _id, _scenario in {
    "Stratos/FaultRecovery-v1": {},
    "Stratos/FaultRecovery-Hard-v1": {"track": "hard", "radiation": (0.1, 0.5), "concurrent": (1, 4),
                                      "random_start": True},
}.items():
    if _id not in _gym.registry:
        _gym.register(_id, entry_point="stratos.envs:FaultRecoveryEnv", kwargs={"scenario": _scenario})
