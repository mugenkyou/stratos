"""
STRATOS — Phase 5.2: RL Policy Benchmarking
training/evaluate_rl_policy.py

Compares a trained PPO agent against baseline policies (no_action, random,
heuristic) using the existing ExperimentRunner infrastructure. Results
are saved in runs/<experiment_name>/ with full dataset + metadata + summary.

This is the training-time check used by the control panel. Its fault recovery
rate is the share of fault steps followed by a clean step. For results with
verified recovery and paired faults, use `stratos run` or `stratos bench`.

Usage:
    python training/evaluate_rl_policy.py \\
        --model-path runs/models/ppo_medium_seed42 \\
        --radiation-profile medium \\
        --episodes 50 \\
        --experiment-name rl_vs_baselines

    python training/evaluate_rl_policy.py \\
        --model-path runs/models/ppo_high_seed7 \\
        --radiation-profile high \\
        --episodes 50 \\
        --experiment-name high_radiation_test
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from stratos.controllers import make_controller
from stratos.environment import (
    FaultInjector,
    StratosGymEnv,
)
from stratos.environment.fault_injection import get_profile
from stratos.research.experiments import ExperimentRunner
from stratos.research.policies import heuristic_policy, make_random_policy, no_action_policy

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Benchmark a trained PPO agent against baseline policies",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--model-path",        required=True,
                    help="Path to saved PPO model (with or without .zip)")
parser.add_argument("--radiation-profile", default="medium",
                    choices=["low", "medium", "high", "storm"],
                    help="Radiation intensity profile for the evaluation environment")
parser.add_argument("--episodes",          type=int, default=50,
                    help="Episodes per policy")
parser.add_argument("--seed",              type=int, default=0,
                    help="Base random seed")
parser.add_argument("--experiment-name",   default="rl_vs_baselines",
                    help="Subfolder name under runs/")
parser.add_argument("--max-steps",         type=int, default=1000,
                    help="Max steps per episode")
parser.add_argument("--reward-version",    default="v2",
                    choices=["v1", "v2", "v3"],
                    help="Reward version used for evaluation (v2 default)")
args = parser.parse_args()

# Normalise model path (strip .zip if supplied)
model_path = args.model_path.removesuffix(".zip")
model_file = model_path + ".zip"
if not os.path.exists(model_file):
    print(f"ERROR: model not found: {model_file}")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

agent = make_controller(f"ppo:{model_path}")    # checks the checkpoint's contract
env = StratosGymEnv(
    fault_injector=FaultInjector(get_profile(args.radiation_profile)),
    max_steps=args.max_steps,
    reward_version=args.reward_version,
    track=agent.track,
)


def ppo_policy(obs: np.ndarray) -> int:
    return int(agent.act(obs, {"step": 0, "diagnosis": None}))

ppo_policy.__name__ = "ppo_agent"

# ---------------------------------------------------------------------------
# Policies for comparison
# ---------------------------------------------------------------------------

policies = {
    "no_action":  no_action_policy,
    "random":     make_random_policy(seed=args.seed),
    "heuristic":  heuristic_policy,
    "ppo_agent":  ppo_policy,
}

# ---------------------------------------------------------------------------
# Run comparison via ExperimentRunner
# ---------------------------------------------------------------------------

print(f"\n{'='*60}")
print("  STRATOS RL Benchmarking — Phase 5.2")
print(f"{'='*60}")
print(f"  Model      : {model_file}")
print(f"  Profile    : {args.radiation_profile}")
print(f"  Reward ver : {args.reward_version}")
print(f"  Episodes   : {args.episodes} per policy × {len(policies)} policies")
print(f"  Experiment : runs/{args.experiment_name}/")
print(f"{'='*60}\n")

runner = ExperimentRunner(env, base_dir="runs", fmt="csv")
results = runner.run_comparison(
    experiment_name=args.experiment_name,
    policies=policies,
    n_episodes=args.episodes,
    seed=args.seed,
)

# ---------------------------------------------------------------------------
# Print results table
# ---------------------------------------------------------------------------

print(f"\n{'-'*72}")
print(f"  {'Policy':<12}  {'Mean Surv':>10}  {'Failure':>8}  "
      f"{'Avg Reward':>11}  {'FaultRecov':>10}  {'Energy':>8}")
print(f"  {'-'*12}  {'-'*10}  {'-'*8}  {'-'*11}  {'-'*10}  {'-'*8}")
for name, s in results.items():
    marker = " <" if name == "ppo_agent" else ""
    frr = f"{s.fault_recovery_rate:.1%}" if hasattr(s, "fault_recovery_rate") else "n/a"
    eng = f"{s.energy_usage:.3f}"       if hasattr(s, "energy_usage")         else "n/a"
    print(f"  {name:<12}  {s.mean_survival:>10.1f}  "
          f"{s.failure_rate:>8.1%}  {s.avg_total_reward:>11.1f}  "
          f"{frr:>10}  {eng:>8}{marker}")
print(f"{'-'*72}")

ppo_s    = results["ppo_agent"].mean_survival
best_bl  = max(results[k].mean_survival for k in ("no_action", "random", "heuristic"))
delta    = ppo_s - best_bl
verdict  = "[Y] PPO outperforms best baseline" if delta > 0 else "[!] PPO does not outperform best baseline"
print(f"\n  PPO vs best baseline: {delta:+.1f} steps  |  {verdict}")
print(f"\n  Results saved to: runs/{args.experiment_name}/")
print(f"{'='*60}\n")
