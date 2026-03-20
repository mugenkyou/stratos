"""
STRATOS Pure Causal RL — Step 1: Telemetry Collection
======================================================
Runs StratosGymEnv with a mixed policy across all 4 radiation profiles
to collect telemetry data for causal DAG learning.

Each phase collects from its own profile only (single_profile param).
Total default: 20k steps per phase → 80k across full curriculum.

Usage:
    python -m stratos.causal.collect_telemetry
    python -m stratos.causal.collect_telemetry --steps 20000 --profile medium --out data/telemetry_medium.parquet
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
from stratos.environment.actions import ActionType
from stratos.environment.state_model import OBS_KEYS

PROFILES = ["low", "medium", "high", "storm"]


def _make_profile(name: str, seed: int) -> RadiationProfile:
    p = INTENSITY_PROFILES[name]
    return RadiationProfile(
        radiation_intensity    = p.radiation_intensity,
        p_seu                  = p.p_seu,
        p_latchup              = p.p_latchup,
        p_telemetry            = p.p_telemetry,
        seu_mag_range          = p.seu_mag_range,
        latchup_drain_range    = p.latchup_drain_range,
        latchup_heat_range     = p.latchup_heat_range,
        telemetry_noise_max    = p.telemetry_noise_max,
        base_seu_rate          = p.base_seu_rate,
        base_latchup_rate      = p.base_latchup_rate,
        base_thermal_rate      = p.base_thermal_rate,
        base_memory_rate       = p.base_memory_rate,
        base_power_rate        = p.base_power_rate,
        thermal_runaway_rate   = p.thermal_runaway_rate,
        memory_corruption_rate = p.memory_corruption_rate,
        power_fault_voltage_noise  = p.power_fault_voltage_noise,
        power_fault_battery_drain  = p.power_fault_battery_drain,
        seed                   = seed,
    )


def _rule_policy(obs: np.ndarray) -> int:
    """Aggressive recovery policy — prioritises fault clearing over everything."""
    seu    = obs[7];  latch  = obs[8];  therm  = obs[9]
    mem    = obs[10]; pwr    = obs[11]
    temp   = obs[3];  cur    = obs[1];  mem_i  = obs[5]

    # Multiple faults — isolate immediately
    active = seu + latch + therm + mem + pwr
    if active >= 2:
        return 6   # ISOLATE_SUBSYSTEM

    # Single fault — targeted response
    if therm or temp > 0.70:  return 5   # THERMAL_THROTTLING
    if latch or cur  > 0.75:  return 4   # POWER_CYCLE
    if mem   or mem_i < 0.50: return 2   # MEMORY_SCRUB
    if seu:                   return 1   # SUBSYSTEM_RESET
    if pwr:                   return 4   # POWER_CYCLE

    # No fault — still shed load proactively if temps rising
    if temp > 0.55:           return 3   # LOAD_SHEDDING
    return 0   # NO_ACTION


def collect(
    total_steps:    int  = 20_000,
    out_path:       str  = "data/telemetry.parquet",
    seed:           int  = 42,
    single_profile: str  = None,
) -> pd.DataFrame:

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    rng            = np.random.default_rng(seed)
    active         = [single_profile] if single_profile else PROFILES
    steps_each     = total_steps // len(active)
    rows: list     = []

    print(f"\n[Telemetry] Collecting {total_steps:,} steps  profile={active}  -> {out_path}")

    for profile_name in active:
        profile = _make_profile(profile_name, int(rng.integers(0, 99999)))
        env     = StratosGymEnv(
            fault_injector = FaultInjector(profile),
            max_steps      = 1000,
            seed           = int(rng.integers(0, 99999)),
            reward_version = "v2",
        )
        obs, _ = env.reset()
        collected = 0

        while collected < steps_each:
            # 75% rule-based, 25% random for exploration coverage
            action = _rule_policy(obs) if rng.random() > 0.10 else int(rng.integers(0, 7))
            next_obs, _, term, trunc, _ = env.step(action)
            row = {k: float(obs[i]) for i, k in enumerate(OBS_KEYS)}
            row["action"]  = action
            row["profile"] = profile_name
            rows.append(row)
            collected += 1
            obs = next_obs
            if term or trunc:
                obs, _ = env.reset()

        print(f"  [{profile_name:<6}] {collected:,} steps done")

    df = pd.DataFrame(rows)
    for col in OBS_KEYS:
        df[col] = df[col].astype("float32")
    df.to_parquet(out_path, index=False)

    print(f"[Telemetry] Saved {len(df):,} rows -> {out_path}")
    print(f"  Fault rates: " + "  ".join(
        f"{c}={df[c].mean():.3f}"
        for c in ["seu_flag","latchup_flag","thermal_fault_flag","memory_fault_flag","power_fault_flag"]
    ))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps",   type=int, default=20_000)
    parser.add_argument("--out",     type=str, default="data/telemetry.parquet")
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--profile", type=str, default=None,
                        choices=["low","medium","high","storm"])
    args = parser.parse_args()
    collect(args.steps, args.out, args.seed, args.profile)
