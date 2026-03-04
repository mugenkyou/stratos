"""
STRATOS Developer Control Panel — Phase 5.3
stratos/developer_control/control_panel.py

Professional dark-themed developer launcher for STRATOS workflows.
Run with:  streamlit run stratos/developer_control/control_panel.py
"""

import os
import subprocess
import sys

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="STRATOS Control Panel",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Minimal CSS overrides
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; padding-bottom: 1rem; }
    h1 { font-size: 1.4rem; font-weight: 600; letter-spacing: 0.05em; }
    h3 { font-size: 0.95rem; font-weight: 600; letter-spacing: 0.08em;
         text-transform: uppercase; color: #4A90E2; margin-bottom: 0.5rem; }
    .stButton > button { font-family: monospace; font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

st.markdown("# STRATOS CONTROL PANEL")
st.caption("Satellite Fault Recovery Simulator — Developer Interface")
st.divider()

PROFILES     = ["low", "medium", "high"]
CONFIGS      = ["(CLI mode)", "ppo_low.yaml", "ppo_medium.yaml", "ppo_high.yaml"]
POLICY_NAMES = ["no_action", "heuristic", "random"]

# ---------------------------------------------------------------------------
# Section 1 — RL Training
# ---------------------------------------------------------------------------

st.markdown("### RL Training")
with st.container():
    cfg_col, prof_col, ts_col, seed_col = st.columns([2, 1, 1, 1])
    selected_cfg    = cfg_col.selectbox("Config file", CONFIGS, key="train_cfg")
    train_profile   = prof_col.selectbox("Profile", PROFILES, index=1, key="train_profile")
    train_timesteps = ts_col.number_input("Timesteps", min_value=1_000,
                                          max_value=5_000_000, value=100_000,
                                          step=10_000, key="train_ts")
    train_seed      = seed_col.number_input("Seed", min_value=0, value=42, key="train_seed")
    train_save      = st.text_input("Save path (blank = auto-named)",
                                     value="", key="train_save",
                                     placeholder="runs/models/ppo_medium_seed42")

    if st.button("Run Training", key="btn_train"):
        use_config = selected_cfg != "(CLI mode)"
        if use_config:
            cmd = [sys.executable, "training/train_ppo.py",
                   f"training/configs/{selected_cfg}",
                   "--timesteps", str(int(train_timesteps)),
                   "--seed",      str(int(train_seed))]
        else:
            cmd = [sys.executable, "training/train_ppo.py",
                   "--profile",   train_profile,
                   "--timesteps", str(int(train_timesteps)),
                   "--seed",      str(int(train_seed))]
        if train_save.strip():
            cmd += ["--save-path", train_save.strip()]

        with st.spinner("Training in progress..."):
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        if result.returncode == 0:
            st.success("Training complete.")
            with st.expander("Training log"):
                st.code(result.stdout[-3000:], language=None)
        else:
            st.error("Training failed.")
            with st.expander("Error log"):
                st.code(result.stderr[-2000:], language=None)

st.divider()

# ---------------------------------------------------------------------------
# Section 2 — Model Evaluation
# ---------------------------------------------------------------------------

st.markdown("### Model Evaluation")
with st.container():
    mp_col, ep_col, pr_col = st.columns([3, 1, 1])
    eval_path    = mp_col.text_input("Model path", value="runs/models/ppo_medium_seed42",
                                      key="eval_path")
    eval_eps     = ep_col.number_input("Episodes", min_value=1, max_value=500,
                                        value=20, key="eval_eps")
    eval_profile = pr_col.selectbox("Profile", PROFILES, index=1, key="eval_profile")
    compare      = st.checkbox("Compare against no_action baseline", value=True, key="eval_cmp")

    if st.button("Run Evaluation", key="btn_eval"):
        model_file = eval_path.removesuffix(".zip") + ".zip"
        if not os.path.exists(os.path.join(ROOT, model_file)):
            st.warning(f"Model not found: {model_file}")
        else:
            cmd = [sys.executable, "training/evaluate_model.py",
                   "--model-path", eval_path.removesuffix(".zip"),
                   "--profile",    eval_profile,
                   "--episodes",   str(int(eval_eps))]
            if compare:
                cmd.append("--compare-baseline")
            with st.spinner("Evaluating..."):
                result = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            if result.returncode == 0:
                st.success("Evaluation complete.")
                st.code(result.stdout, language=None)
            else:
                st.error("Evaluation failed.")
                st.code(result.stderr, language=None)

st.divider()

# ---------------------------------------------------------------------------
# Section 3 — Baseline Experiments
# ---------------------------------------------------------------------------

st.markdown("### Baseline Experiments")
with st.container():
    pr3_col, ep3_col, seed3_col = st.columns(3)
    exp_profile = pr3_col.selectbox("Profile", PROFILES, index=1, key="exp_profile")
    exp_eps     = ep3_col.number_input("Episodes per policy", min_value=1, max_value=500,
                                        value=30, key="exp_eps")
    exp_seed    = seed3_col.number_input("Seed", min_value=0, value=42, key="exp_seed")
    exp_name    = st.text_input("Experiment name", value="baseline_comparison", key="exp_name")

    if st.button("Run Comparison", key="btn_exp"):
        from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
        from stratos.experiments import ExperimentRunner
        from stratos.policies import no_action_policy, heuristic_policy, make_random_policy
        import pandas as pd

        with st.spinner("Running experiments..."):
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
                          "random":    make_random_policy(int(exp_seed)),
                          "heuristic": heuristic_policy},
                n_episodes=int(exp_eps), seed=int(exp_seed),
            )
        rows = [{"Policy": n, "Mean Survival": f"{s.mean_survival:.1f}",
                 "Failure Rate": f"{s.failure_rate:.1%}",
                 "Avg Reward": f"{s.avg_total_reward:.1f}"}
                for n, s in results.items()]
        st.success(f"Saved to runs/{exp_name}/")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------------------------
# Section 4 — Dataset Generation
# ---------------------------------------------------------------------------

st.markdown("### Dataset Generation")
with st.container():
    pol4_col, ep4_col, seed4_col, pr4_col = st.columns(4)
    ds_policy  = pol4_col.selectbox("Policy", POLICY_NAMES, key="ds_policy")
    ds_eps     = ep4_col.number_input("Episodes", min_value=1, max_value=1000,
                                       value=50, key="ds_eps")
    ds_seed    = seed4_col.number_input("Seed", min_value=0, value=42, key="ds_seed")
    ds_profile = pr4_col.selectbox("Profile", PROFILES, index=1, key="ds_profile")

    if st.button("Collect Dataset", key="btn_ds"):
        from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile
        from stratos.dataset import DatasetBuilder
        from stratos.policies import no_action_policy, heuristic_policy, make_random_policy

        policy_map = {"no_action": no_action_policy,
                      "heuristic": heuristic_policy,
                      "random":    make_random_policy(int(ds_seed))}

        with st.spinner("Collecting trajectories..."):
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
        st.success(f"Saved to stratos/logs/  —  {len(df):,} rows x {len(df.columns)} columns")
        st.dataframe(df.head(15), use_container_width=True, hide_index=True)
