from .actions import ActionEffect, ActionProcessor, ActionType
from .fault_injection import (
    INTENSITY_PROFILES,
    FaultEvent,
    FaultInjector,
    FaultType,
    RadiationProfile,
)
from .state_model import StateBounds, StateTransition, SubsystemState
from .stratos_env import StratosEnv

# Phase 4: Gymnasium wrapper — optional, gracefully absent if gymnasium not installed
try:
    from .gym_env import StratosGymEnv
    _GYM_AVAILABLE = True
except ImportError:
    _GYM_AVAILABLE = False

__all__ = [
    # Phase 1
    "SubsystemState",
    "StateBounds",
    "StateTransition",
    "StratosEnv",
    # Phase 2
    "FaultType",
    "FaultEvent",
    "RadiationProfile",
    "FaultInjector",
    "INTENSITY_PROFILES",
    # Phase 3
    "ActionType",
    "ActionProcessor",
    "ActionEffect",
    # Phase 4
    "StratosGymEnv",
]
