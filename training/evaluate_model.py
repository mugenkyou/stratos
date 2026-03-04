"""
STRATOS — Model Evaluation Script
training/evaluate_model.py

Usage:
    python training/evaluate_model.py --model-path runs/ppo_model --episodes 20
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
from stable_baselines3 import PPO

parser = argparse.ArgumentParser(description="Evaluate a saved STRATOS PPO model")
parser.add_argument("--model-path", required=True)
parser.add_argument("--profile",    default="medium", choices=["low", "medium", "high"])
parser.add_argument("--episodes",   type=int, default=20)
parser.add_argument("--seed",       type=int, default=0)
args = parser.parse_args()

p = INTENSITY_PROFILES[args.profile]
profile = RadiationProfile(
    p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
    seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
    latchup_heat_range=p.latchup_heat_range,
    telemetry_noise_max=p.telemetry_noise_max, seed=args.seed,
)
env = StratosGymEnv(fault_injector=FaultInjector(profile), max_steps=1000)
model = PPO.load(args.model_path, env=env)

print(f"Evaluating {args.model_path} over {args.episodes} episodes ({args.profile} radiation)\n")

survivals, rewards = [], []
for ep in range(args.episodes):
    obs, _ = env.reset(seed=args.seed + ep)
    total_reward, steps = 0.0, 0
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, r, terminated, truncated, _ = env.step(action)
        total_reward += r
        steps += 1
    survivals.append(steps)
    rewards.append(total_reward)
    print(f"  Episode {ep+1:>3}: {steps:>5} steps  reward={total_reward:>8.1f}  {'FAIL' if terminated else 'timeout'}")

print(f"\nMean survival : {np.mean(survivals):.1f} steps")
print(f"Mean reward   : {np.mean(rewards):.1f}")
print(f"Failure rate  : {sum(1 for s in survivals if s < 1000) / len(survivals):.1%}")
