"""
Loads extensions.

An installed package advertises a module in the "stratos.plugins" entry-point
group. Importing the module runs its @register_* decorators:

    [project.entry-points."stratos.plugins"]
    my_plugin = "my_package.stratos_plugin"

The module must declare the contract it was written for:

    STRATOS_CONTRACT = "obs_v1/action_v1"

A single file works too, without packaging: ``stratos run --plugin FILE`` or
the STRATOS_PLUGINS variable (paths separated like PATH). Plugins are Python
code with your permissions, so only load ones you trust.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import warnings
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Dict, List

from stratos.contracts import ACTION_CONTRACT, OBS_V1

GROUP = "stratos.plugins"
VARIABLE = "STRATOS_PLUGINS"
CONTRACT = f"{OBS_V1.name}/{ACTION_CONTRACT}"
_loaded: Dict[str, Dict[str, Any]] = {}


def _registries() -> List[dict]:
    from stratos.controllers.base import _REGISTRY
    from stratos.environment.custom_faults import CUSTOM_FAULTS
    from stratos.environment.state_model import PHYSICS_PRESETS
    from stratos.metrics import METRICS
    from stratos.rewards import REWARDS
    from stratos.tasks.registry import _TASK_BUNDLES
    return [_REGISTRY, CUSTOM_FAULTS, PHYSICS_PRESETS, METRICS, REWARDS, _TASK_BUNDLES]


def _load(name: str, version: str, load) -> None:
    """Import one plugin. A plugin that fails leaves nothing registered."""
    registries = _registries()
    before = [dict(r) for r in registries]
    entry = _loaded[name] = {"version": version, "status": "loaded", "error": None}
    try:
        module = load()
        declared = getattr(module, "STRATOS_CONTRACT", None)
        if declared != CONTRACT:
            raise ValueError(f"declares STRATOS_CONTRACT = {declared!r}, this version needs {CONTRACT!r}")
    except Exception as exc:  # a broken plugin must not stop the others
        for registry, saved in zip(registries, before):
            registry.clear()
            registry.update(saved)
        entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        warnings.warn(f"STRATOS plugin {name!r} was not loaded: {entry['error']}", stacklevel=3)


def _load_file(path: Path):
    spec = importlib.util.spec_from_file_location(f"stratos_plugin_{path.stem}", path)
    if spec is None or spec.loader is None or not path.is_file():
        raise FileNotFoundError(f"no plugin file {path.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_plugins() -> Dict[str, Dict[str, Any]]:
    """Load every plugin not loaded yet. Returns {name: version, status, error}."""
    for point in entry_points(group=GROUP):
        if point.name not in _loaded:
            _load(point.name, point.dist.version if point.dist else "unknown", point.load)
    for text in filter(None, os.environ.get(VARIABLE, "").split(os.pathsep)):
        path = Path(text)
        if path.name not in _loaded:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else "missing"
            _load(path.name, f"sha256:{digest}", lambda p=path: _load_file(p))
    return {name: dict(entry) for name, entry in _loaded.items()}


def add_plugin_file(path: "str | Path") -> None:
    """Load a plugin file here and in every worker process started later."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"no plugin file {path}")
    current = [p for p in os.environ.get(VARIABLE, "").split(os.pathsep) if p]
    if str(path) not in current:
        os.environ[VARIABLE] = os.pathsep.join([*current, str(path)])
    entry = load_plugins()[path.name]
    if entry["status"] == "failed":
        raise ValueError(f"plugin {path.name}: {entry['error']}")
