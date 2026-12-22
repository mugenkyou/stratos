"""One experiment runner: manifest in, stored run out."""

from stratos.plugins import load_plugins
from stratos.runner.execute import cancel, run, run_episode, verify_results
from stratos.runner.manifest import ControllerSpec, Manifest
from stratos.runner.scenario import build_env

load_plugins()    # last, because a plugin may import this package

__all__ = ["ControllerSpec", "Manifest", "build_env", "cancel", "run", "run_episode", "verify_results"]
