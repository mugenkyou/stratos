"""
OpenEnv HTTP and WebSocket server.

    python -m stratos.server.app            # port 7860, or $PORT

Every client session gets its own simulator.
"""

from __future__ import annotations

import os

from openenv.core.env_server import create_app

from stratos.environment.fault_injection import FaultInjector, get_profile
from stratos.environment.gym_env import StratosGymEnv
from stratos.interface.models import StratosAction, StratosObservation
from stratos.interface.openenv_wrapper import StratosOpenEnv


def create_env() -> StratosOpenEnv:
    """One environment, configured from STRATOS_* variables."""
    get = os.environ.get
    return StratosOpenEnv(StratosGymEnv(
        fault_injector=FaultInjector(get_profile(get("STRATOS_RADIATION", "medium"))),
        physics=get("STRATOS_PRESET", "default_v1"),
        reward_version=get("STRATOS_REWARD", "v2"),
        max_steps=int(get("STRATOS_MAX_STEPS", "1000")),
    ))


app = create_app(create_env, StratosAction, StratosObservation, env_name="stratos",
                 max_concurrent_envs=int(os.environ.get("STRATOS_MAX_SESSIONS", "16")))


def main() -> None:
    import uvicorn
    uvicorn.run(app, host=os.environ.get("STRATOS_HOST", "127.0.0.1"),
                port=int(os.environ.get("PORT", "7860")))


if __name__ == "__main__":
    main()
