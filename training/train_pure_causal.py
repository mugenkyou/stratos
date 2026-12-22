"""
STRATOS Pure Causal RL — 4-Phase Curriculum Training
====================================================
No neural network and no gradient descent: telemetry -> graph -> equations.

    python training/train_pure_causal.py configs/causal_curriculum.yaml
    python training/train_pure_causal.py configs/causal_curriculum.yaml --track telemetry

--track privileged (default) fits on true fault flags and its policy also reads
hidden simulator state. --track telemetry fits on flags estimated from public
sensors. The two are never comparable; each policy file records its track.

The YAML file's phases, alpha and sample cap are used; earlier versions of this
script ignored them. Output defaults to runs/causal so that the published
models in models/causal are not overwritten.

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
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from stratos.causal.collect_telemetry import collect as collect_telemetry
from stratos.causal.dag_discovery import CausalDAGLearner
from stratos.causal.scm import PureCausalPolicy, StructuralCausalModel
from stratos.controllers.causal import CausalPrivileged, CausalSensor
from stratos.environment import FaultInjector, StratosGymEnv
from stratos.environment.fault_injection import get_profile
from stratos.environment.state_model import OBS_KEYS, PHYSICS_PRESETS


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
parser.add_argument("--alpha",        type=float, default=_yaml_cfg.get("causal", {}).get("alpha", 0.05))
parser.add_argument("--max-samples",  type=int,
                    default=_yaml_cfg.get("causal", {}).get("max_telemetry_samples", 50_000))
parser.add_argument("--track",        choices=["privileged", "telemetry"],
                    default=_yaml_cfg.get("track", "privileged"))
parser.add_argument("--physics",      choices=list(PHYSICS_PRESETS),
                    default=_yaml_cfg.get("physics", "default_v1"))
parser.add_argument("--steps",        type=int, help="override telemetry steps per phase")
parser.add_argument("--episodes",     type=int, help="override evaluation episodes per phase")
parser.add_argument("--out-dir",      type=str, default=None)
args = parser.parse_args(_raw)

if args.out_dir is None:
    args.out_dir = f"runs/causal/{args.track}"
os.makedirs(args.out_dir, exist_ok=True)

if _yaml_cfg.get("phases"):
    PHASES = [{"index": p["index"], "name": p["name"], "profile": p["radiation_profile"],
               "description": p["description"], "telemetry_steps": p["telemetry_steps"],
               "eval_episodes": p["eval_episodes"], "max_steps": p["max_steps"]}
              for p in _yaml_cfg["phases"]]
for _phase in PHASES:
    _phase["telemetry_steps"] = args.steps or _phase["telemetry_steps"]
    _phase["eval_episodes"] = args.episodes or _phase["eval_episodes"]


def evaluate_policy(
    path:       str,
    profile:    str,
    n_episodes: int,
    seed:       int,
    max_steps:  int = 1000,
) -> dict:
    controller = (CausalPrivileged if args.track == "privileged" else CausalSensor)(path)
    env = StratosGymEnv(
        fault_injector = FaultInjector(get_profile(profile)),
        max_steps      = max_steps,
        seed           = seed + 999,
        track          = args.track,
        physics        = args.physics,
    )

    ep_lengths:      list[int]   = []
    ep_rewards:      list[float] = []
    ep_faults:       list[int]   = []
    correct_actions: list[int]   = []
    full_survival:   int         = 0

    for ep in range(n_episodes):
        obs, _  = env.reset()
        controller.reset(env.episode_seed)
        ep_len  = ep_rew = ep_fault = 0
        done    = False

        while not done:
            action = controller.act(obs, {"state": env.core.state})
            info = controller.last

            obs, reward, term, trunc, env_info = env.step(action)
            done   = term or trunc
            ep_len += 1
            ep_rew += reward

            ep_fault += len(env.core.events_at(ep_len))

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

    tel_path = f"{args.out_dir}/telemetry_phase{idx}_{pname.lower()}.parquet"
    print(f"\n[Phase {idx}] Step 1: Collecting {phase['telemetry_steps']:,} telemetry steps...")
    _, limits = collect_telemetry(
        total_steps    = phase["telemetry_steps"],
        out_path       = tel_path,
        seed           = seed + idx,
        single_profile = phase["profile"],
        track          = args.track,
        physics        = args.physics,
    )

    dag_path = f"{args.out_dir}/dag_phase{idx}_{pname.lower()}.pkl"
    print(f"\n[Phase {idx}] Step 2: Learning causal DAG (PC algorithm)...")
    learner = CausalDAGLearner(alpha=args.alpha, max_samples=args.max_samples)
    learner.fit(tel_path)
    learner.save(dag_path)

    print(f"\n[Phase {idx}] Step 3: Fitting Structural Causal Model (OLS)...")
    df   = pd.read_parquet(tel_path)[list(OBS_KEYS)]
    data = df.values.astype(np.float32)
    scm  = StructuralCausalModel(learner.dag, learner.origin)
    scm.fit(data)

    policy   = PureCausalPolicy(scm, args.track, limits)
    pol_path = f"{args.out_dir}/causal_policy_phase{idx}_{pname.lower()}.json"
    policy.save(pol_path)

    print(f"\n[Phase {idx}] Step 4: Evaluating ({phase['eval_episodes']} episodes, target {phase['max_steps']} steps)...")
    metrics = evaluate_policy(
        path       = pol_path,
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
        "max_steps": phase["max_steps"], "track": args.track,
        "graph_origin": learner.origin, "physics": args.physics,
        "elapsed_s": round(elapsed, 1), "policy_path": pol_path,
        "dag_path": dag_path, **metrics,
    }


def main():
    print(f"\n{'='*62}")
    print(f"  STRATOS — Pure Causal RL  |  4-Phase Curriculum")
    print(f"{'='*62}")
    print(f"  Algorithm    : SCM + Do-Calculus (linear SCM)")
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
        final = f"{args.out_dir}/causal_policy_final.json"
        shutil.copy(summaries[-1]["policy_path"], final)
        print(f"  Final   → {final}")
    print(f"\n{'='*62}\n")


if __name__ == "__main__":
    main()