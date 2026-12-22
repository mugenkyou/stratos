"""
Causal step 1: telemetry collection.

Runs a mixed policy (90% rules, 10% random) and logs one row per step in the
13-node layout used by the graph.

--track privileged   the original pipeline: true fault flags
--track telemetry    public sensors, with fault flags estimated from them

    python -m stratos.causal.collect_telemetry --steps 20000 --profile medium
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from stratos.contracts import PRIVILEGED_V1
from stratos.controllers.baselines import rule_policy
from stratos.controllers.causal import FaultEstimator
from stratos.environment import FaultInjector, StratosGymEnv
from stratos.environment.fault_injection import DEFAULT_PROFILE_SET, get_profile

PROFILES = ["low", "medium", "high", "storm"]


def calibrate_estimator(profile: str, seed: int, physics: "str | None" = None,
                        steps: int = 5_000) -> FaultEstimator:
    """
    Learn how much each sensor moves without faults, at the profile's noise
    level. Assumes an operator has fault-free telemetry, such as a ground test.
    """
    from stratos.environment.fault_injection import FaultSchedule
    env = StratosGymEnv(
        fault_injector=FaultInjector(get_profile(profile), schedule=FaultSchedule()),
        seed=seed, physics=physics)
    rng = np.random.default_rng([seed, 1])
    rows, obs = [], env.reset()[0]
    for _ in range(steps):
        rows.append(obs)
        # The policy's own actions move the sensors too, so include them.
        action = int(rng.integers(7)) if rng.random() < 0.05 else 0
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs = env.reset()[0]
    return FaultEstimator.calibrate(np.array(rows))


def collect(
    total_steps:    int  = 20_000,
    out_path:       str  = "data/telemetry.parquet",
    seed:           int  = 42,
    single_profile: Optional[str] = None,
    track:          str  = "privileged",
    physics:        Optional[str] = None,
    profile_set:    str  = DEFAULT_PROFILE_SET,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Returns (rows, estimator limits). The limits are empty on the privileged track."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    rng    = np.random.default_rng(seed)
    active = [single_profile] if single_profile else PROFILES
    rows, estimator = [], None
    if track == "telemetry":
        estimator = calibrate_estimator(active[-1], seed, physics)

    print(f"\n[Telemetry] Collecting {total_steps:,} steps  profile={active}  track={track}  -> {out_path}")
    for profile_name in active:
        env = StratosGymEnv(
            fault_injector = FaultInjector(get_profile(profile_name, profile_set=profile_set)),
            max_steps      = 1000,
            seed           = int(rng.integers(2**31 - 1)),
            track          = track,
            physics        = physics,
        )

        def view(obs):
            return estimator.update(obs) if estimator else obs

        def reset(env=env):
            if estimator:
                estimator.reset()
            return view(env.reset()[0])

        obs = reset()
        for _ in range(total_steps // len(active)):
            action = rule_policy(obs) if rng.random() > 0.10 else int(rng.integers(0, 7))
            rows.append({**PRIVILEGED_V1.as_dict(obs), "action": action, "profile": profile_name})
            raw, _, terminated, truncated, _ = env.step(action)
            obs = reset() if terminated or truncated else view(raw)

    df = pd.DataFrame(rows).astype({k: "float32" for k in PRIVILEGED_V1.names})
    df.to_parquet(out_path, index=False)
    print("[Telemetry] Fault rates: " + "  ".join(
        f"{c}={df[c].mean():.3f}" for c in PRIVILEGED_V1.names if c.endswith("_flag")))
    return df, (estimator.limits if estimator else {})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",   type=int, default=20_000)
    parser.add_argument("--out",     type=str, default="data/telemetry.parquet")
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--profile", type=str, default=None, choices=PROFILES)
    parser.add_argument("--track",   choices=["privileged", "telemetry"], default="privileged")
    parser.add_argument("--physics", default=None)
    args = parser.parse_args()
    collect(args.steps, args.out, args.seed, args.profile, args.track, args.physics)
