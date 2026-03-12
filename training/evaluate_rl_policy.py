"""
STRATOS — Phase 5.2: RL Policy Benchmarking
training/evaluate_rl_policy.py

Compares a trained PPO agent against baseline policies (no_action, random,
heuristic) using the existing ExperimentRunner infrastructure. Results
are saved in runs/<experiment_name>/ with full dataset + metadata + summary.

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
import json
import os
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from stable_baselines3 import PPO

from stratos.environment import (
    StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile,
)
from stratos.research.experiments import ExperimentRunner
from stratos.research.policies import no_action_policy, heuristic_policy, make_random_policy

# ---------------------------------------------------------------------------
# Model Format Detection
# ---------------------------------------------------------------------------

def inspect_model_format(model_file: str) -> dict:
    """
    Inspects a model zip file and returns format information.
    
    Returns:
        dict with keys: 'format' (str), 'is_sb3' (bool), 'obs_space' (tuple|None), 'details' (dict)
    """
    info = {
        'format': 'unknown',
        'is_sb3': False,
        'obs_space': None,
        'action_space': None,
        'details': {}
    }
    
    try:
        with zipfile.ZipFile(model_file, 'r') as z:
            files = z.namelist()
            info['details']['files'] = files
            
            # Check for Stable-Baselines3 format
            if 'data' in files and 'policy.pth' in files:
                info['format'] = 'stable-baselines3'
                info['is_sb3'] = True
                
                # Try to read observation/action space from data
                try:
                    data_content = z.read('data')
                    # SB3 uses pickle format, try to extract space info from JSON if available
                    import pickle
                    data = pickle.loads(data_content)
                    if 'observation_space' in data:
                        obs_space = data['observation_space']
                        info['obs_space'] = (obs_space.shape[0] if hasattr(obs_space, 'shape') else None)
                    if 'action_space' in data:
                        action_space = data['action_space']
                        info['action_space'] = (action_space.n if hasattr(action_space, 'n') else None)
                except Exception:
                    pass
                    
            # Check for custom causal RL format
            elif 'discovery.pt' in files and 'scm.pt' in files:
                info['format'] = 'causal-rl'
                info['is_sb3'] = False
                
                # Try to read causal accuracy
                if 'causal_accuracy.json' in files:
                    try:
                        acc_data = json.loads(z.read('causal_accuracy.json'))
                        info['details']['causal_accuracy'] = acc_data
                    except Exception:
                        pass
    
    except Exception as e:
        info['details']['error'] = str(e)
    
    return info


def print_model_compatibility_error(model_file: str, error: Exception, model_info: dict):
    """Prints a user-friendly error message about model compatibility."""
    print(f"\n{'='*60}")
    print(f"  [!] MODEL COMPATIBILITY ERROR")
    print(f"{'='*60}")
    print(f"  Model file: {model_file}")
    print(f"  Format: {model_info['format']}")
    print(f"")
    
    error_type = type(error).__name__
    
    if error_type == "AssertionError" and "No data found" in str(error):
        print(f"  Issue: Model file is empty or corrupted")
        print(f"")
        print(f"  This can happen when:")
        print(f"    • Training was interrupted before saving")
        print(f"    • The file was not properly written")
        print(f"    • Wrong model format (not Stable-Baselines3)")
        print(f"")
        if not model_info['is_sb3']:
            print(f"  [X] This model format ({model_info['format']}) is not compatible")
            print(f"     with the PPO evaluation script.")
            print(f"")
            print(f"  Model contains: {', '.join(model_info['details'].get('files', []))}")
    
    elif error_type == "ValueError" and "Observation spaces do not match" in str(error):
        print(f"  Issue: Model trained on different environment version")
        print(f"")
        if model_info['obs_space']:
            print(f"    Model expects : {model_info['obs_space']} observations")
        print(f"    Current env   : 13 observations")
        print(f"")
        print(f"  This model was trained on an older environment version.")
        print(f"  You need to retrain with the current environment.")
    
    else:
        print(f"  Error: {error}")
        print(f"")
        print(f"  Details:")
        if model_info['is_sb3']:
            print(f"    • Format: Stable-Baselines3 PPO [OK]")
            if model_info['obs_space']:
                print(f"    • Observation space: {model_info['obs_space']}")
            if model_info['action_space']:
                print(f"    • Action space: {model_info['action_space']}")
        else:
            print(f"    • Format: {model_info['format']} ✗")
            print(f"    • Not a Stable-Baselines3 model")
    
    print(f"")
    print(f"  [>>] Suggestion:")
    print(f"     Train a new model: python training\\train_ppo.py --profile medium --timesteps 100000")
    print(f"{'='*60}\n")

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
                    choices=["v1", "v2"],
                    help="Reward version used for evaluation (v2 default)")
args = parser.parse_args()

# Normalise model path (strip .zip if supplied)
model_path = args.model_path.removesuffix(".zip")
model_file = model_path + ".zip"
if not os.path.exists(model_file):
    print(f"\n{'='*60}")
    print(f"  [X] ERROR: Model file not found")
    print(f"{'='*60}")
    print(f"  Looking for: {model_file}")
    print(f"")
    print(f"  Available models in models/:")
    models_dir = "models"
    if os.path.exists(models_dir):
        model_files = [f for f in os.listdir(models_dir) if f.endswith('.zip')]
        if model_files:
            for mf in model_files:
                print(f"    • {mf[:-4]}")
        else:
            print(f"    (no .zip files found)")
    else:
        print(f"    (models/ directory does not exist)")
    print(f"")
    print(f"  [>>] Train a new model:")
    print(f"     python training\\train_ppo.py --profile medium --timesteps 100000")
    print(f"{'='*60}\n")
    sys.exit(1)

# Inspect model format before loading
print(f"")
print(f"Inspecting model: {model_file}")
model_info = inspect_model_format(model_file)
print(f"  Format detected: {model_info['format']}")
if model_info['obs_space']:
    print(f"  Observation space: {model_info['obs_space']} dimensions")
print(f"")

# Check if it's a compatible format
if not model_info['is_sb3']:
    print(f"{'='*60}")
    print(f"  [!] INCOMPATIBLE MODEL FORMAT")
    print(f"{'='*60}")
    print(f"  Model format: {model_info['format']}")
    print(f"  Expected: stable-baselines3")
    print(f"")
    print(f"  This evaluation script only supports Stable-Baselines3 PPO models.")
    print(f"")
    print(f"  Model contains: {', '.join(model_info['details'].get('files', []))[:100]}...")
    print(f"")
    print(f"  [>>] To evaluate this model, you need a custom evaluation script")
    print(f"     that matches the model's training framework.")
    print(f"{'='*60}\n")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

p = INTENSITY_PROFILES[args.radiation_profile]
profile = RadiationProfile(
    p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
    seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
    latchup_heat_range=p.latchup_heat_range,
    telemetry_noise_max=p.telemetry_noise_max, seed=args.seed,
)
env = StratosGymEnv(
    fault_injector=FaultInjector(profile),
    max_steps=args.max_steps,
    reward_version=args.reward_version,
)

# ---------------------------------------------------------------------------
# Load PPO Model with error handling
# ---------------------------------------------------------------------------

try:
    model = PPO.load(model_path, env=env)
    print(f"[OK] Model loaded successfully")
    print(f"")
except Exception as e:
    print_model_compatibility_error(model_file, e, model_info)
    sys.exit(1)

# ---------------------------------------------------------------------------
# PPO policy wrapper  →  callable(obs: np.ndarray) -> int
# ---------------------------------------------------------------------------

def ppo_policy(obs: np.ndarray) -> int:
    """Wraps PPO.predict() into the standard policy(obs)->int interface."""
    action, _ = model.predict(obs, deterministic=True)
    return int(action)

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
print(f"  STRATOS RL Benchmarking — Phase 5.2")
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
