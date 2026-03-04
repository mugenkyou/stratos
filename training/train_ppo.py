"""
STRATOS — PPO Training Script
training/train_ppo.py

Usage:
    python training/train_ppo.py --profile medium --timesteps 100000 --seed 42
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
from stable_baselines3 import PPO

parser = argparse.ArgumentParser(description="Train a PPO agent on STRATOS")
parser.add_argument("--profile",    default="medium", choices=["low", "medium", "high"])
parser.add_argument("--timesteps",  type=int, default=100_000)
parser.add_argument("--seed",       type=int, default=42)
parser.add_argument("--save-path",  default=None,
                    help="Output path without .zip extension. "
                         "Defaults to runs/models/ppo_{profile}_seed{seed}")
args = parser.parse_args()

# Auto-generate named path if not specified
if args.save_path is None:
    args.save_path = f"runs/models/ppo_{args.profile}_seed{args.seed}"

p = INTENSITY_PROFILES[args.profile]
profile = RadiationProfile(
    p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
    seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
    latchup_heat_range=p.latchup_heat_range,
    telemetry_noise_max=p.telemetry_noise_max, seed=args.seed,
)
env = StratosGymEnv(fault_injector=FaultInjector(profile), max_steps=1000)

print(f"Training PPO — profile={args.profile}, timesteps={args.timesteps:,}, seed={args.seed}")
model = PPO("MlpPolicy", env, verbose=1, seed=args.seed)
model.learn(total_timesteps=args.timesteps)

os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
model.save(args.save_path)
print(f"\nModel saved to: {args.save_path}.zip")
