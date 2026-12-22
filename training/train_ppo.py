"""
STRATOS — Phase 5.1 / 5.3: PPO Training Script
training/train_ppo.py

Trains a PPO agent on the STRATOS satellite fault recovery environment.
Supports both CLI arguments and YAML config files for reproducibility.

Usage (CLI):
    python training/train_ppo.py --profile medium --timesteps 200000 --seed 42

Usage (YAML config):
    python training/train_ppo.py configs/ppo_medium.yaml
    python training/train_ppo.py configs/ppo_high.yaml --timesteps 50000

If a config file is given, its values are the defaults and CLI flags override them.

Model output:
    runs/models/{experiment_name}_seed{seed}.zip            (config mode)
    runs/models/ppo_{profile}_{reward}_seed{seed}.zip       (CLI mode)
A .contract.json file next to it records the observation, action, reward and
physics versions; load_ppo() needs it.

Reproducibility: one seed fixes the network, the environment and the faults.
Repeated CPU runs with the same package versions match; GPU runs may not.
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

from stratos.contracts import ACTION_CONTRACT, CheckpointSpec
from stratos.environment import FaultInjector, StratosGymEnv
from stratos.environment.fault_injection import DEFAULT_PROFILE_SET, PROFILE_SETS, get_profile
from stratos.environment.state_model import PHYSICS_PRESETS

# ---------------------------------------------------------------------------
# YAML config loader
# ---------------------------------------------------------------------------

def load_yaml_config(path: str) -> dict:
    try:
        import yaml
    except ImportError:
        print("ERROR: PyYAML not installed. Run: pip install pyyaml")
        sys.exit(1)
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

# Detect if first positional arg is a YAML config
yaml_config: dict = {}
yaml_experiment_name: str | None = None

raw_args = sys.argv[1:]
config_file: str | None = None
if raw_args and raw_args[0].endswith(".yaml") and not raw_args[0].startswith("-"):
    config_file = raw_args[0]
    raw_args = raw_args[1:]
    yaml_config = load_yaml_config(config_file)
    yaml_experiment_name = yaml_config.get("experiment_name")

ppo_cfg = yaml_config.get("ppo", {})

parser = argparse.ArgumentParser(
    description="Train a PPO agent on STRATOS",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--profile",    default=yaml_config.get("radiation_profile", "medium"),
                    choices=["low", "medium", "high", "storm"])
parser.add_argument("--timesteps",  type=int, default=yaml_config.get("timesteps", 100_000))
parser.add_argument("--seed",       type=int, default=yaml_config.get("seed", 42))
parser.add_argument("--max-steps",  type=int, default=yaml_config.get("max_steps", 1000),
                    help="Target episode length (survival goal)")
parser.add_argument("--save-path",  default=None,
                    help="Output path (no .zip). Defaults to auto-named path.")
parser.add_argument("--reward-version", default=yaml_config.get("reward_version", "v2"),
                    choices=["v1", "v2", "v3"],
                    help="Reward function version")
parser.add_argument("--physics", default=yaml_config.get("physics", "default_v1"),
                    choices=list(PHYSICS_PRESETS), help="Memory physics preset")
parser.add_argument("--profile-set", default=yaml_config.get("profile_set", DEFAULT_PROFILE_SET),
                    choices=list(PROFILE_SETS), help="Version of the radiation profiles")
parser.add_argument("--track", default=yaml_config.get("track", "telemetry"),
                    choices=["telemetry", "privileged"],
                    help="telemetry = public sensors; privileged adds the true fault flags")
parser.add_argument("--holdout", action="store_true", default=yaml_config.get("holdout", False),
                    help="Leave the held-out fault types out of training")

# PPO hyperparameters (optimized for long-horizon survival)
parser.add_argument("--lr",         type=float, default=ppo_cfg.get("learning_rate", 3e-4))
parser.add_argument("--gamma",      type=float, default=ppo_cfg.get("gamma", 0.995))
parser.add_argument("--n-steps",    type=int,   default=ppo_cfg.get("n_steps", 4096))
parser.add_argument("--batch-size", type=int,   default=ppo_cfg.get("batch_size", 256))
parser.add_argument("--ent-coef",   type=float, default=ppo_cfg.get("ent_coef", 0.05))
parser.add_argument("--gae-lambda", type=float, default=ppo_cfg.get("gae_lambda", 0.98))
parser.add_argument("--net-arch",   type=str,   default=ppo_cfg.get("net_arch", "256,256"),
                    help="Network architecture as comma-separated layer sizes")

args = parser.parse_args(raw_args)

# Auto-name save path
if args.save_path is None:
    if yaml_experiment_name:
        args.save_path = f"runs/models/{yaml_experiment_name}_seed{args.seed}"
    else:
        args.save_path = f"runs/models/ppo_{args.profile}_{args.reward_version}_seed{args.seed}"


# ---------------------------------------------------------------------------
# Progress callback
# ---------------------------------------------------------------------------

class EpisodeSummaryCallback(BaseCallback):
    """Prints a rolling summary every rollout."""

    def __init__(self, log_interval: int = 10, verbose: int = 0):
        super().__init__(verbose)
        self._log_interval = log_interval
        self._ep_rewards: list[float] = []
        self._ep_lengths: list[int]   = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._ep_rewards.append(info["episode"]["r"])
                self._ep_lengths.append(info["episode"]["l"])
        return True

    def _on_rollout_end(self) -> None:
        if not self._ep_rewards:
            return
        mr = np.mean(self._ep_rewards[-self._log_interval:])
        ml = np.mean(self._ep_lengths[-self._log_interval:])
        print(f"  [rollout] episodes={len(self._ep_rewards):>5}  "
              f"mean_reward={mr:>8.1f}  mean_survival={ml:>6.1f} steps")


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

env = StratosGymEnv(
    fault_injector=FaultInjector(get_profile(args.profile, profile_set=args.profile_set)),
    max_steps=args.max_steps,
    seed=args.seed,
    reward_version=args.reward_version,
    training_mode=args.holdout,
    track=args.track,
    physics=args.physics,
)

# ---------------------------------------------------------------------------
# PPO model with custom architecture
# ---------------------------------------------------------------------------

# Parse network architecture
net_arch = [int(x) for x in args.net_arch.split(",")]
policy_kwargs = dict(net_arch=net_arch)

model = PPO(
    policy="MlpPolicy",
    env=env,
    learning_rate=args.lr,
    gamma=args.gamma,
    n_steps=args.n_steps,
    batch_size=args.batch_size,
    n_epochs=10,
    gae_lambda=args.gae_lambda,
    clip_range=0.2,
    ent_coef=args.ent_coef,
    policy_kwargs=policy_kwargs,
    verbose=1,
    seed=args.seed,
    device="cpu",    # small MLPs train faster on the CPU than on a GPU
)

# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

config_label = f"  Config     : {config_file}" if config_file else ""
print(f"\n{'='*60}")
print(f"  STRATOS PPO Training")
print(f"{'='*60}")
if config_label:
    print(config_label)
print(f"  Profile    : {args.profile} ({args.profile_set}), physics {args.physics}")
print(f"  Track      : {env.contract.track} ({env.contract.name})")
print(f"  Reward ver : {args.reward_version}")
print(f"  Timesteps  : {args.timesteps:,}")
print(f"  Seed       : {args.seed}")
print(f"  LR / Gamma : {args.lr} / {args.gamma}")
print(f"  n_steps    : {args.n_steps}  batch={args.batch_size}  ent={args.ent_coef}")
print(f"  gae_lambda : {args.gae_lambda}  net_arch={net_arch}")
print(f"  Save path  : {args.save_path}.zip")
print(f"{'='*60}\n")

t0 = time.time()
model.learn(
    total_timesteps=args.timesteps,
    callback=EpisodeSummaryCallback(log_interval=10),
)
elapsed = time.time() - t0

args.save_path = args.save_path.removesuffix(".zip")
os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
model.save(args.save_path)
CheckpointSpec(
    obs_contract=env.contract.name, track=env.contract.track, obs_dim=env.contract.dim,
    action_contract=ACTION_CONTRACT, n_actions=int(env.action_space.n),
    architecture=f"ppo-mlp-{args.net_arch}",
    engine={"physics_preset": args.physics, "profile": args.profile,
            "profile_set": args.profile_set, "max_steps": args.max_steps,
            "holdout": args.holdout},
    reward_version=args.reward_version,
    extra={"timesteps": model.num_timesteps, "seed": args.seed, "seconds": round(elapsed, 1)},
).save(args.save_path)

print(f"\n{'='*60}")
print(f"  Training complete in {elapsed:.1f}s")
print(f"  Model saved  ->  {args.save_path}.zip")
print(f"{'='*60}\n")
