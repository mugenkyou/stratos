"""
STRATOS — Phase 5.1: PPO Training Script
training/train_ppo.py

Trains a PPO agent on the STRATOS satellite fault recovery environment.
Models are saved to runs/models/ with a named format to avoid overwrites.

Usage:
    python training/train_ppo.py
    python training/train_ppo.py --profile high --timesteps 200000 --seed 7
    python training/train_ppo.py --profile medium --save-path runs/models/my_run
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from stratos.environment import (
    StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
)

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Train a PPO agent on STRATOS",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--profile",    default="medium", choices=["low", "medium", "high"],
                    help="Radiation intensity profile")
parser.add_argument("--timesteps",  type=int, default=100_000,
                    help="Total environment timesteps to train for")
parser.add_argument("--seed",       type=int, default=42,
                    help="Random seed for reproducibility")
parser.add_argument("--max-steps",  type=int, default=1000,
                    help="Max steps per episode")
parser.add_argument("--save-path",  default=None,
                    help="Output path (no .zip). Default: runs/models/ppo_{profile}_seed{seed}")
args = parser.parse_args()

if args.save_path is None:
    args.save_path = f"runs/models/ppo_{args.profile}_seed{args.seed}"

# ---------------------------------------------------------------------------
# Progress callback
# ---------------------------------------------------------------------------

class EpisodeSummaryCallback(BaseCallback):
    """Prints a rolling summary every log_interval rollouts."""

    def __init__(self, log_interval: int = 10, verbose: int = 0):
        super().__init__(verbose)
        self._log_interval = log_interval
        self._ep_rewards:  list[float] = []
        self._ep_lengths:  list[int]   = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
                self._ep_lengths.append(info["episode"]["l"])
        return True

    def _on_rollout_end(self) -> None:
        if not self._ep_rewards:
            return
        n  = len(self._ep_rewards)
        mr = np.mean(self._ep_rewards[-self._log_interval:])
        ml = np.mean(self._ep_lengths[-self._log_interval:])
        print(f"  [rollout] episodes={n:>5}  "
              f"mean_reward={mr:>8.1f}  mean_survival={ml:>6.1f} steps")

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

p = INTENSITY_PROFILES[args.profile]
profile = RadiationProfile(
    p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
    seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
    latchup_heat_range=p.latchup_heat_range,
    telemetry_noise_max=p.telemetry_noise_max, seed=args.seed,
)
env = StratosGymEnv(
    fault_injector=FaultInjector(profile),
    max_steps=args.max_steps,
)

# ---------------------------------------------------------------------------
# PPO model — Phase 5.1 specified hyperparameters
# ---------------------------------------------------------------------------

model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    gamma=0.99,
    n_steps=2048,
    batch_size=64,
    n_epochs=10,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.01,          # small entropy bonus → encourages exploration
    verbose=1,
    seed=args.seed,
)

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

print(f"\n{'='*60}")
print(f"  STRATOS PPO Training — Phase 5.1")
print(f"{'='*60}")
print(f"  Profile   : {args.profile}")
print(f"  Timesteps : {args.timesteps:,}")
print(f"  Seed      : {args.seed}")
print(f"  Save path : {args.save_path}.zip")
print(f"  Max steps : {args.max_steps}")
print(f"{'='*60}\n")

t0 = time.time()
model.learn(
    total_timesteps=args.timesteps,
    callback=EpisodeSummaryCallback(log_interval=10),
)
elapsed = time.time() - t0

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
model.save(args.save_path)

print(f"\n{'='*60}")
print(f"  Training complete in {elapsed:.1f}s")
print(f"  Model saved → {args.save_path}.zip")
print(f"{'='*60}\n")
