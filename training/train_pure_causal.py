"""
STRATOS Pure Causal RL — 4-Phase Curriculum Training (v5 OPTIMIZED)
===================================================================
NO neural network. NO gradient descent. NO trial and error.

v5: OPTIMIZED policy thresholds for maximum survival.
    - Earlier thermal intervention (0.35 vs 0.40)
    - Battery conservation at critical levels
    - Increased telemetry for better SCM fitting

    Physics ceiling: ~1285 steps (battery drain = 0.0007/step)
    Target: Consistently reach 1000 steps in all 4 phases.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
from stratos.environment.state_model import OBS_KEYS
from stratos.causal.collect_telemetry import collect as collect_telemetry, _make_profile
from stratos.causal.dag_discovery import CausalDAGLearner
from stratos.causal.scm import StructuralCausalModel, PureCausalPolicy


PHASES = [
    {"index": 1, "name": "LOW",    "profile": "low",    "description": "Rare faults",              "telemetry_steps": 20_000, "eval_episodes": 50,  "max_steps": 1000},
    {"index": 2, "name": "MEDIUM", "profile": "medium", "description": "Moderate faults",           "telemetry_steps": 20_000, "eval_episodes": 100, "max_steps": 1000},
    {"index": 3, "name": "HIGH",   "profile": "high",   "description": "Frequent cascades",         "telemetry_steps": 20_000, "eval_episodes": 150, "max_steps": 1000},
    {"index": 4, "name": "STORM",  "profile": "storm",  "description": "Solar particle event",      "telemetry_steps": 20_000, "eval_episodes": 200, "max_steps": 1000},
]


def _load_yaml(path):
    try:
        import yaml
    except ImportError:
        print("pip install pyyaml"); sys.exit(1)
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)

_raw = sys.argv[1:]
_yaml_cfg = {}
if _raw and _raw[0].endswith(".yaml") and not _raw[0].startswith("-"):
    _yaml_cfg = _load_yaml(_raw[0])
    _raw = _raw[1:]

parser = argparse.ArgumentParser(description="STRATOS Pure Causal RL Curriculum")
parser.add_argument("--resume-phase", type=int, default=1, choices=[1, 2, 3, 4])
parser.add_argument("--seed",         type=int, default=_yaml_cfg.get("seed", 42))
parser.add_argument("--alpha",        type=float, default=0.05)
parser.add_argument("--out-dir",      type=str, default="models/causal")
args = parser.parse_args(_raw)

os.makedirs(args.out_dir,      exist_ok=True)
os.makedirs("data/curriculum", exist_ok=True)


def evaluate_policy(
    policy:     PureCausalPolicy,
    profile:    str,
    n_episodes: int,
    seed:       int,
    max_steps:  int = 1000,
) -> dict:
    profile_obj = _make_profile(profile, seed)
    env = StratosGymEnv(
        fault_injector = FaultInjector(profile_obj),
        max_steps      = max_steps,
        seed           = seed + 999,
        reward_version = "v2",
    )

    ep_lengths:      list[int]   = []
    ep_rewards:      list[float] = []
    ep_faults:       list[int]   = []
    correct_actions: list[int]   = []
    full_survival:   int         = 0

    for ep in range(n_episodes):
        obs, _  = env.reset()
        ep_len  = ep_rew = ep_fault = 0
        done    = False

        while not done:
            # Pass core_state so policy can see battery + cpu_health
            core_state = env.core.state
            action, info = policy.select_action(obs, core_state=core_state)

            obs, reward, term, trunc, env_info = env.step(action)
            done   = term or trunc
            ep_len += 1
            ep_rew += reward

            if env_info.get("fault_type"):
                ep_fault += 1

            if info["reason"] == "causal_selection":
                pred_fs = info.get("predicted_fault_sum", 999)
                correct_actions.append(
                    1 if pred_fs < info["fault_sum_before"] else 0
                )

        ep_lengths.append(ep_len)
        ep_rewards.append(ep_rew)
        ep_faults.append(ep_fault)
        if trunc:
            full_survival += 1

    return {
        "mean_survival":       round(float(np.mean(ep_lengths)),  2),
        "max_survival":        int(max(ep_lengths)),
        "full_survival_rate":  round(full_survival / n_episodes,  4),
        "mean_reward":         round(float(np.mean(ep_rewards)),  4),
        "mean_faults":         round(float(np.mean(ep_faults)),   2),
        "causal_accuracy":     round(float(np.mean(correct_actions))
                                     if correct_actions else 0.0, 4),
        "episodes":            n_episodes,
    }


def run_phase(phase: dict, seed: int) -> dict:
    idx   = phase["index"]
    pname = phase["name"]

    print(f"\n{'='*62}")
    print(f"  PHASE {idx} — {pname}  |  {phase['description']}")
    print(f"{'='*62}")

    t0 = time.time()

    tel_path = f"data/curriculum/telemetry_phase{idx}_{pname.lower()}.parquet"
    print(f"\n[Phase {idx}] Step 1: Collecting {phase['telemetry_steps']:,} telemetry steps...")
    collect_telemetry(
        total_steps    = phase["telemetry_steps"],
        out_path       = tel_path,
        seed           = seed + idx,
        single_profile = phase["profile"],
    )

    dag_path = f"{args.out_dir}/dag_phase{idx}_{pname.lower()}.pkl"
    print(f"\n[Phase {idx}] Step 2: Learning causal DAG (PC algorithm)...")
    learner = CausalDAGLearner(alpha=args.alpha)
    learner.fit(tel_path)
    learner.save(dag_path)

    print(f"\n[Phase {idx}] Step 3: Fitting Structural Causal Model (OLS)...")
    df   = pd.read_parquet(tel_path)[list(OBS_KEYS)]
    data = df.values.astype(np.float32)
    scm  = StructuralCausalModel(learner.dag)
    scm.fit(data)

    policy   = PureCausalPolicy(scm)
    pol_path = f"{args.out_dir}/causal_policy_phase{idx}_{pname.lower()}.pkl"
    policy.save(pol_path)

    print(f"\n[Phase {idx}] Step 4: Evaluating ({phase['eval_episodes']} episodes, target {phase['max_steps']} steps)...")
    metrics = evaluate_policy(
        policy     = policy,
        profile    = phase["profile"],
        n_episodes = phase["eval_episodes"],
        seed       = seed + idx * 100,
        max_steps  = phase["max_steps"],
    )

    elapsed = time.time() - t0

    print(f"\n[Phase {idx}] Results:")
    print(f"  mean_survival     : {metrics['mean_survival']:.1f} / {phase['max_steps']} steps")
    print(f"  max_survival      : {metrics['max_survival']} steps")
    print(f"  full_survival_rate: {metrics['full_survival_rate']:.2%}  (hit {phase['max_steps']} steps)")
    print(f"  mean_reward       : {metrics['mean_reward']:.4f}")
    print(f"  mean_faults       : {metrics['mean_faults']:.2f}")
    print(f"  causal_accuracy   : {metrics['causal_accuracy']:.2%}")
    print(f"  elapsed           : {elapsed:.1f}s")

    return {
        "phase": idx, "name": pname, "profile": phase["profile"],
        "max_steps": phase["max_steps"],
        "elapsed_s": round(elapsed, 1), "policy_path": pol_path,
        "dag_path": dag_path, **metrics,
    }


def main():
    print(f"\n{'='*62}")
    print(f"  STRATOS — Pure Causal RL  |  4-Phase Curriculum")
    print(f"{'='*62}")
    print(f"  Algorithm    : SCM + Do-Calculus (optimized v5)")
    print(f"  No neural net. No gradient. No trial and error.")
    print(f"  Physics ceiling : ~1285 steps (battery drain = 0.0007/step)")
    print(f"  Target       : 1000 steps survival in all 4 phases")
    print(f"  Seed         : {args.seed}")
    print(f"  Output dir   : {args.out_dir}/")

    summaries: list[dict] = []

    for phase in PHASES:
        if phase["index"] < args.resume_phase:
            continue
        summary = run_phase(phase, seed=args.seed)
        summaries.append(summary)

    print(f"\n{'='*62}")
    print(f"  CURRICULUM COMPLETE")
    print(f"{'='*62}")
    print(f"  {'Ph':<4} {'Profile':<8} {'Survival':>10} {'Max':>6} "
          f"{'Full%':>7} {'Reward':>9} {'CF_Acc':>8} {'Time':>7}")
    print(f"  {'-'*64}")
    for s in summaries:
        print(f"  {s['phase']:<4} {s['name']:<8} "
              f"{s['mean_survival']:>10.1f} "
              f"{s['max_survival']:>6} "
              f"{s['full_survival_rate']:>7.2%} "
              f"{s['mean_reward']:>9.4f} "
              f"{s['causal_accuracy']:>8.2%} "
              f"{s['elapsed_s']:>6.1f}s")

    summary_path = f"{args.out_dir}/curriculum_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summaries, f, indent=2)
    print(f"\n  Summary → {summary_path}")

    if summaries:
        import shutil
        final = f"{args.out_dir}/causal_policy_final.pkl"
        shutil.copy(summaries[-1]["policy_path"], final)
        print(f"  Final   → {final}")
    print(f"\n{'='*62}\n")


if __name__ == "__main__":
    main()