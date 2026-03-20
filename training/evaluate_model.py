"""
STRATOS — Phase 5.1: PPO Evaluation Script
training/evaluate_model.py

Loads a trained PPO model and evaluates it over N episodes,
reporting per-episode survival, reward, and aggregate statistics.

Usage:
    python training/evaluate_model.py --model-path runs/models/ppo_medium_seed42
    python training/evaluate_model.py --model-path runs/models/ppo_high_seed7 --episodes 50
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from stable_baselines3 import PPO

from stratos.environment import (
    StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
)
from stratos.research.policies import no_action_policy

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Evaluate a trained STRATOS PPO model",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--model-path", required=True,
                    help="Path to saved model (without .zip)")
parser.add_argument("--profile",    default="medium", choices=["low", "medium", "high"],
                    help="Radiation profile used at evaluation time")
parser.add_argument("--episodes",   type=int, default=20,
                    help="Number of evaluation episodes")
parser.add_argument("--max-steps",  type=int, default=1000,
                    help="Max steps per episode")
parser.add_argument("--seed",       type=int, default=0,
                    help="Base seed (episode seed = seed + episode index)")
parser.add_argument("--compare-baseline", action="store_true",
                    help="Also run no_action baseline for comparison")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Environment factory
# ---------------------------------------------------------------------------

def make_env(seed: int) -> StratosGymEnv:
    p = INTENSITY_PROFILES[args.profile]
    profile = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosGymEnv(fault_injector=FaultInjector(profile), max_steps=args.max_steps)


# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------

model_file = args.model_path + ".zip"
if not os.path.exists(model_file):
    print(f"ERROR: model file not found: {model_file}")
    sys.exit(1)

env = make_env(args.seed)
model = PPO.load(args.model_path, env=env)

# ---------------------------------------------------------------------------
# Evaluation helper
# ---------------------------------------------------------------------------

def run_episodes(policy_fn, label: str) -> tuple[list[int], list[float], list[bool]]:
    """Run N episodes with policy_fn(obs)->int. Returns survivals, rewards, terminated flags."""
    survivals, rewards, terminated_flags = [], [], []

    print(f"\n{'-'*58}")
    print(f"  {label}")
    print(f"{'-'*58}")
    print(f"  {'Ep':>4}  {'Steps':>6}  {'Reward':>9}  {'Outcome'}")
    print(f"  {'':->4}  {'':->6}  {'':->9}  {'':->10}")

    for ep in range(args.episodes):
        ep_env = make_env(args.seed + ep)
        obs, _ = ep_env.reset(seed=args.seed + ep)
        total_r, steps = 0.0, 0
        done = False
        while not done:
            action = policy_fn(obs)
            obs, r, terminated, truncated, _ = ep_env.step(action)
            total_r += r
            steps += 1
            done = terminated or truncated
        outcome = "FAIL" if terminated else "timeout"
        print(f"  {ep+1:>4}  {steps:>6}  {total_r:>9.1f}  {outcome}")
        survivals.append(steps)
        rewards.append(total_r)
        terminated_flags.append(terminated)

    return survivals, rewards, terminated_flags


def print_summary(label: str, survivals: list[int],
                  rewards: list[float], terminated_flags: list[bool]) -> None:
    print(f"\n  Summary — {label}")
    print(f"  {'Mean survival':<22}: {np.mean(survivals):.1f} steps")
    print(f"  {'Median survival':<22}: {np.median(survivals):.1f} steps")
    print(f"  {'Min / Max survival':<22}: {min(survivals)} / {max(survivals)}")
    print(f"  {'Failure rate':<22}: {np.mean(terminated_flags):.1%}")
    print(f"  {'Mean total reward':<22}: {np.mean(rewards):.1f}")


# ---------------------------------------------------------------------------
# Run PPO evaluation
# ---------------------------------------------------------------------------

print(f"\n{'='*58}")
print(f"  STRATOS PPO Evaluation — Phase 5.1")
print(f"{'='*58}")
print(f"  Model   : {args.model_path}.zip")
print(f"  Profile : {args.profile}  |  Episodes : {args.episodes}")
print(f"{'='*58}")

def ppo_policy(obs):
    action, _ = model.predict(obs, deterministic=True)
    return int(action)

ppo_s, ppo_r, ppo_t = run_episodes(ppo_policy, f"PPO Agent ({args.profile} radiation)")
print_summary("PPO", ppo_s, ppo_r, ppo_t)

# ---------------------------------------------------------------------------
# Optional: compare against no-action baseline
# ---------------------------------------------------------------------------

if args.compare_baseline:
    def no_action_fn(obs):
        return no_action_policy(obs)

    bl_s, bl_r, bl_t = run_episodes(no_action_fn, "Baseline: no_action")
    print_summary("no_action baseline", bl_s, bl_r, bl_t)

    delta = np.mean(ppo_s) - np.mean(bl_s)
    print(f"\n  PPO vs no_action: {delta:+.1f} steps mean survival")
    verdict = "[PASS] PPO outperforms baseline" if delta > 0 else "[WARN] PPO does not outperform baseline"
    print(f"  {verdict}")

print(f"\n{'='*58}\n")
