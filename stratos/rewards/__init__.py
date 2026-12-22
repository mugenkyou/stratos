"""
Versioned reward functions.

compute(version, obs, action, terminated) is the single entry point used by
every interface. ``terminated`` means a hardware failure; a time limit is not
a failure and carries no penalty. The definitions of V1, V2 and V3 are fixed.
"""

from __future__ import annotations

from typing import Dict, Tuple

from . import reward_v1, reward_v2, reward_v3
from .reward_v1 import FAILURE_PENALTY, SURVIVAL_BONUS, compute_reward

REWARDS = {
    "v1": lambda obs, action, terminated: reward_v1.compute_reward(action, terminated),
    "v2": reward_v2.compute_reward,
    "v3": reward_v3.compute_reward,
}


def resolve_version(version: str) -> str:
    key = str(version).lower()
    if key not in REWARDS:
        raise ValueError(f"Unknown reward version {version!r}. Choose from: {', '.join(REWARDS)}")
    return key


def compute(version: str, obs: dict, action: int, terminated: bool) -> Tuple[float, Dict[str, float]]:
    """Return (total, named components). The components sum to the total."""
    return REWARDS[resolve_version(version)](obs, action, terminated)


__all__ = ["REWARDS", "compute", "compute_reward", "resolve_version", "SURVIVAL_BONUS", "FAILURE_PENALTY"]
