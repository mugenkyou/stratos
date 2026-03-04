"""
STRATOS Control Panel — Phase 4.3
stratos/developer_control/control_panel.py

Developer launcher for core STRATOS workflows.
Run with:  streamlit run stratos/developer_control/control_panel.py
"""

import os
import subprocess
import sys
import time

import streamlit as st

# Ensure repo root is on the path when launched from any directory
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="STRATOS Control Panel", page_icon="🛰️", layout="wide")
st.title("🛰️ STRATOS Control Panel")
st.caption("Satellite Fault Recovery Simulator — Developer Launcher")
st.divider()

PROFILES = ["low", "medium", "high"]

# ---------------------------------------------------------------------------
# Section 1 — RL Training
# ---------------------------------------------------------------------------
with st.expander("🧠 Train RL Agent (PPO)", expanded=True):
    c1, c2, c3 = st.columns(3)
    train_profile   = c1.selectbox("Radiation profile", PROFILES, index=1, key="train_profile")
    train_timesteps = c2.number_input("Timesteps", min_value=1_000, max_value=5_000_000,
                                      value=100_000, step=10_000, key="train_ts")
    train_seed      = c3.number_input("Seed", min_value=0, value=42, key="train_seed")
    train_save      = st.text_input("Save path (leave blank for auto)", value="", key="train_save")

    if st.button("▶ Start Training", key="btn_train"):
        cmd = [sys.executable, "training/train_ppo.py",
               "--profile", train_profile,
               "--timesteps", str(int(train_timesteps)),
               "--seed", str(int(train_seed))]
        if train_save.strip():
            cmd += ["--save-path", train_save.strip()]
        # If blank → train_ppo.py auto-names: runs/models/ppo_{profile}_seed{seed}
        with st.spinner("Training in progress…"):
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if result.returncode == 0:
            st.success("Training complete!")
            st.code(result.stdout[-2000:])
        else:
            st.error("Training failed.")
            st.code(result.stderr[-2000:])

st.divider()

# ---------------------------------------------------------------------------
# Section 2 — Policy Evaluation
# ---------------------------------------------------------------------------
with st.expander("📊 Evaluate Saved Model", expanded=False):
    c1, c2, c3 = st.columns(3)
    eval_path    = c1.text_input("Model path (.zip)", value="runs/ppo_model", key="eval_path")
    eval_profile = c2.selectbox("Radiation profile", PROFILES, index=1, key="eval_profile")
    eval_eps     = c3.number_input("Episodes", min_value=1, max_value=500, value=20, key="eval_eps")

    if st.button("▶ Evaluate", key="btn_eval"):
        if not os.path.exists(eval_path + ".zip"):
            st.warning(f"Model file not found: {eval_path}.zip")
        else:
            cmd = [sys.executable, "training/evaluate_model.py",
                   "--model-path", eval_path,
                   "--profile", eval_profile,
                   "--episodes", str(int(eval_eps))]
            with st.spinner("Evaluating…"):
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            if result.returncode == 0:
                st.success("Done!")
                st.code(result.stdout)
            else:
                st.error("Evaluation failed.")
                st.code(result.stderr)

st.divider()

# ---------------------------------------------------------------------------
# Section 3 — Baseline Experiments
# ---------------------------------------------------------------------------
with st.expander("🔬 Run Baseline Experiment", expanded=False):
    c1, c2, c3 = st.columns(3)
    exp_profile = c1.selectbox("Radiation profile", PROFILES, index=1, key="exp_profile")
    exp_eps     = c2.number_input("Episodes per policy", min_value=1, max_value=500,
                                  value=30, key="exp_eps")
    exp_seed    = c3.number_input("Seed", min_value=0, value=42, key="exp_seed")
    exp_name    = st.text_input("Experiment name", value="baseline_comparison", key="exp_name")

    if st.button("▶ Run Comparison", key="btn_exp"):
        from stratos.environment import (StratosGymEnv, FaultInjector,
                                         INTENSITY_PROFILES, RadiationProfile)
        from stratos.experiments import ExperimentRunner
        from stratos.policies import no_action_policy, heuristic_policy, make_random_policy

        with st.spinner("Running baseline experiments…"):
            p = INTENSITY_PROFILES[exp_profile]
            profile = RadiationProfile(
                p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
                seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
                latchup_heat_range=p.latchup_heat_range,
                telemetry_noise_max=p.telemetry_noise_max, seed=int(exp_seed),
            )
            env = StratosGymEnv(fault_injector=FaultInjector(profile), max_steps=1000)
            runner = ExperimentRunner(env, base_dir="runs", fmt="csv")
            results = runner.run_comparison(
                experiment_name=exp_name,
                policies={"no_action": no_action_policy,
                          "random": make_random_policy(int(exp_seed)),
                          "heuristic": heuristic_policy},
                n_episodes=int(exp_eps), seed=int(exp_seed),
            )

        import pandas as pd
        rows = [{"Policy": n, "Mean Survival": f"{s.mean_survival:.1f}",
                 "Failure Rate": f"{s.failure_rate:.1%}",
                 "Avg Reward": f"{s.avg_total_reward:.1f}"}
                for n, s in results.items()]
        st.success(f"Saved to runs/{exp_name}/")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Section 4 — Dataset Generation
# ---------------------------------------------------------------------------
with st.expander("💾 Generate Dataset", expanded=False):
    c1, c2, c3 = st.columns(3)
    ds_policy  = c1.selectbox("Policy", ["no_action", "heuristic", "random"], key="ds_policy")
    ds_eps     = c2.number_input("Episodes", min_value=1, max_value=1000, value=50, key="ds_eps")
    ds_seed    = c3.number_input("Seed", min_value=0, value=42, key="ds_seed")
    ds_profile = st.selectbox("Radiation profile", PROFILES, index=1, key="ds_profile")

    if st.button("▶ Collect Dataset", key="btn_ds"):
        from stratos.environment import (StratosGymEnv, FaultInjector,
                                         INTENSITY_PROFILES, RadiationProfile)
        from stratos.dataset import DatasetBuilder
        from stratos.policies import (no_action_policy, heuristic_policy, make_random_policy)

        policy_map = {"no_action": no_action_policy,
                      "heuristic": heuristic_policy,
                      "random":    make_random_policy(int(ds_seed))}

        with st.spinner("Collecting trajectories…"):
            p = INTENSITY_PROFILES[ds_profile]
            profile = RadiationProfile(
                p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
                seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
                latchup_heat_range=p.latchup_heat_range,
                telemetry_noise_max=p.telemetry_noise_max, seed=int(ds_seed),
            )
            env = StratosGymEnv(fault_injector=FaultInjector(profile), max_steps=1000)
            builder = DatasetBuilder(env)
            df = builder.collect(
                n_episodes=int(ds_eps), seed=int(ds_seed),
                save_path="stratos/logs", fmt="csv",
                policy_name=ds_policy,
            )

        st.success(f"Dataset saved to stratos/logs/  —  {len(df):,} rows × {len(df.columns)} columns")
        st.dataframe(df.head(20), use_container_width=True)
