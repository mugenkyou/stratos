"""
STRATOS — Custom Evaluation Script for Causal RL Models
training/evaluate_causal_rl.py

Evaluates causal RL models (discovery.pt, policy.pt, scm.pt format) against
baseline policies using the existing ExperimentRunner infrastructure.

Usage:
    python training/evaluate_causal_rl.py \\
        --model-path models/casual_rl \\
        --radiation-profile medium \\
        --episodes 50 \\
        --experiment-name causal_rl_eval
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import torch
import torch.nn as nn

from stratos.environment import (
    StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile,
)
from stratos.research.experiments import ExperimentRunner
from stratos.research.policies import no_action_policy, heuristic_policy, make_random_policy

# ---------------------------------------------------------------------------
# Causal RL Policy Network Architecture
# ---------------------------------------------------------------------------

class CausalRLPolicy(nn.Module):
    """
    Reconstructed policy network for causal RL models.
    Attempts to match the architecture used during training.
    """
    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
    
    def forward(self, obs: torch.Tensor):
        """Returns action logits and value estimate."""
        return self.actor(obs), self.critic(obs)
    
    def get_action(self, obs: torch.Tensor, deterministic: bool = True):
        """Get action from observation."""
        with torch.no_grad():
            logits, _ = self.forward(obs)
            if deterministic:
                action = torch.argmax(logits, dim=-1)
            else:
                probs = torch.softmax(logits, dim=-1)
                action = torch.multinomial(probs, 1).squeeze(-1)
        return action


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_causal_rl_model(model_path: str, device: str = 'cpu'):
    """
    Load a causal RL model from a zip file.
    
    Args:
        model_path: Path to model zip file (without .zip extension)
        device: Device to load model on ('cpu' or 'cuda')
    
    Returns:
        Tuple of (policy_network, config, causal_accuracy)
    """
    model_file = f"{model_path}.zip"
    
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found: {model_file}")
    
    # Extract to temporary directory
    import tempfile
    temp_dir = tempfile.mkdtemp()
    
    with zipfile.ZipFile(model_file, 'r') as z:
        z.extractall(temp_dir)
    
    # Load configuration
    config_path = os.path.join(temp_dir, 'config.json')
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Load causal accuracy (optional)
    causal_accuracy = None
    acc_path = os.path.join(temp_dir, 'causal_accuracy.json')
    if os.path.exists(acc_path):
        with open(acc_path, 'r') as f:
            causal_accuracy = json.load(f)
    
    # Load policy state dict
    policy_path = os.path.join(temp_dir, 'policy.pt')
    policy_state = torch.load(policy_path, map_location=device)
    
    # Try to infer observation and action dimensions from state dict
    # Look for first layer weight shape
    first_layer_key = None
    for key in policy_state.keys():
        if 'actor' in key and 'weight' in key and '0' in key:
            first_layer_key = key
            break
    
    if first_layer_key:
        obs_dim = policy_state[first_layer_key].shape[1]
    else:
        # Default fallback - STRATOS env observation space
        obs_dim = 13
    
    # Infer action dimension from last actor layer
    last_actor_key = None
    for key in reversed(list(policy_state.keys())):
        if 'actor' in key and 'weight' in key:
            last_actor_key = key
            break
    
    if last_actor_key:
        action_dim = policy_state[last_actor_key].shape[0]
    else:
        # Default fallback - STRATOS env action space
        action_dim = 7
    
    # Create policy network
    hidden_dim = config.get('policy_hidden', 256)
    policy = CausalRLPolicy(obs_dim, action_dim, hidden_dim)
    
    # Load state dict with error handling
    try:
        policy.load_state_dict(policy_state)
    except RuntimeError as e:
        print(f"[!] Warning: State dict mismatch. Attempting partial load...")
        print(f"  Error: {e}")
        # Try to load compatible layers only
        own_state = policy.state_dict()
        for name, param in policy_state.items():
            if name in own_state and own_state[name].shape == param.shape:
                own_state[name] = param
        policy.load_state_dict(own_state)
    
    policy.to(device)
    policy.eval()
    
    print(f"[OK] Causal RL policy loaded")
    print(f"  Observation dim: {obs_dim}")
    print(f"  Action dim: {action_dim}")
    print(f"  Hidden dim: {hidden_dim}")
    if causal_accuracy:
        avg_acc = np.mean(list(causal_accuracy.values())) if isinstance(causal_accuracy, dict) else causal_accuracy
        print(f"  Causal accuracy: {avg_acc:.3f}")
    
    return policy, config, causal_accuracy


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Benchmark a trained Causal RL agent against baseline policies",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument("--model-path",        required=True,
                    help="Path to saved Causal RL model (with or without .zip)")
parser.add_argument("--radiation-profile", default="medium",
                    choices=["low", "medium", "high", "storm"],
                    help="Radiation intensity profile for the evaluation environment")
parser.add_argument("--episodes",          type=int, default=50,
                    help="Episodes per policy")
parser.add_argument("--seed",              type=int, default=0,
                    help="Base random seed")
parser.add_argument("--experiment-name",   default="causal_rl_eval",
                    help="Subfolder name under runs/")
parser.add_argument("--max-steps",         type=int, default=1000,
                    help="Max steps per episode")
parser.add_argument("--reward-version",    default="v2",
                    choices=["v1", "v2"],
                    help="Reward version used for evaluation (v2 default)")
parser.add_argument("--device",            default="cpu",
                    choices=["cpu", "cuda"],
                    help="Device to run model on")
parser.add_argument("--deterministic",     action="store_true", default=True,
                    help="Use deterministic actions (default: True)")
args = parser.parse_args()

# Normalise model path (strip .zip if supplied)
model_path = args.model_path.removesuffix(".zip")

# ---------------------------------------------------------------------------
# Load Model
# ---------------------------------------------------------------------------

print(f"\n{'='*60}")
print(f"  STRATOS Causal RL Evaluation")
print(f"{'='*60}")
print(f"  Model path: {model_path}.zip")
print(f"")

try:
    policy_net, config, causal_acc = load_causal_rl_model(model_path, device=args.device)
except Exception as e:
    print(f"[X] Error loading model: {e}")
    print(f"\n[>>] Make sure this is a valid Causal RL model with:")
    print(f"   - policy.pt")
    print(f"   - config.json")
    print(f"   - discovery.pt (optional)")
    print(f"   - scm.pt (optional)")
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
# Policy wrapper  →  callable(obs: np.ndarray) -> int
# ---------------------------------------------------------------------------

def causal_rl_policy(obs: np.ndarray) -> int:
    """Wraps Causal RL policy for evaluation interface."""
    obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(args.device)
    action = policy_net.get_action(obs_tensor, deterministic=args.deterministic)
    return int(action.item())

causal_rl_policy.__name__ = "causal_rl_agent"

# ---------------------------------------------------------------------------
# Policies for comparison
# ---------------------------------------------------------------------------

policies = {
    "no_action":        no_action_policy,
    "random":           make_random_policy(seed=args.seed),
    "heuristic":        heuristic_policy,
    "causal_rl_agent":  causal_rl_policy,
}

# ---------------------------------------------------------------------------
# Run comparison via ExperimentRunner
# ---------------------------------------------------------------------------

print(f"{'='*60}")
print(f"  STRATOS Causal RL Benchmarking")
print(f"{'='*60}")
print(f"  Model      : {model_path}.zip")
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
print(f"  {'Policy':<18}  {'Mean Surv':>10}  {'Failure':>8}  "
      f"{'Avg Reward':>11}  {'FaultRecov':>10}  {'Energy':>8}")
print(f"  {'-'*18}  {'-'*10}  {'-'*8}  {'-'*11}  {'-'*10}  {'-'*8}")
for name, s in results.items():
    marker = " <" if name == "causal_rl_agent" else ""
    frr = f"{s.fault_recovery_rate:.1%}" if hasattr(s, "fault_recovery_rate") else "n/a"
    eng = f"{s.energy_usage:.3f}"       if hasattr(s, "energy_usage")         else "n/a"
    print(f"  {name:<18}  {s.mean_survival:>10.1f}  "
          f"{s.failure_rate:>8.1%}  {s.avg_total_reward:>11.1f}  "
          f"{frr:>10}  {eng:>8}{marker}")
print(f"{'-'*72}")

agent_s  = results["causal_rl_agent"].mean_survival
best_bl  = max(results[k].mean_survival for k in ("no_action", "random", "heuristic"))
delta    = agent_s - best_bl
verdict  = "[Y] Causal RL outperforms best baseline" if delta > 0 else "[!] Causal RL does not outperform best baseline"
print(f"\n  Causal RL vs best baseline: {delta:+.1f} steps  |  {verdict}")

if causal_acc:
    print(f"\n  Causal Model Info:")
    if isinstance(causal_acc, dict):
        for key, val in causal_acc.items():
            print(f"    {key}: {val:.3f}")
    else:
        print(f"    Average accuracy: {causal_acc:.3f}")

print(f"\n  Results saved to: runs/{args.experiment_name}/")
print(f"{'='*60}\n")
