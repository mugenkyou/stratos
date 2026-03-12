"""
STRATOS Experiment Control Panel — Phase 6 (Professional UI)
stratos/ui/control_panel.py

Dark mission-control style research dashboard.
Run with:  streamlit run stratos/ui/control_panel.py
"""

import json
import os
import re
import subprocess
import sys
import zipfile

import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="STRATOS Experiment Control Panel",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Global CSS — dark mission control theme
# ---------------------------------------------------------------------------

st.markdown("""
<style>
  /* ---- Typography ---- */
  html, body, .stMarkdown, .stCode,
  input, select, textarea, button {
      font-family: 'IBM Plex Mono', 'Courier New', monospace !important;
  }

  /* ---- Page background ---- */
  .stApp { background-color: #0E1117; }

  /* ---- Sidebar ---- */
  [data-testid="stSidebar"] {
      background-color: #13161C;
      border-right: 1px solid #2A2E38;
  }
  [data-testid="stSidebar"] * { font-family: 'IBM Plex Mono', monospace !important; }

  /* ---- Main area frame ---- */
  .block-container {
      background-color: #0E1117;
      padding-top: 1.6rem;
      padding-bottom: 2rem;
      max-width: 1600px;
  }

  /* ---- Section headers ---- */
  h1 {
      font-size: 1.25rem !important;
      font-weight: 700 !important;
      color: #EAEAEA !important;
      letter-spacing: 0.12em !important;
      text-transform: uppercase !important;
      border-bottom: 1px solid #2A2E38;
      padding-bottom: 6px;
      margin-bottom: 1rem !important;
  }
  h2 {
      font-size: 0.80rem !important;
      font-weight: 600 !important;
      color: #4A90E2 !important;
      letter-spacing: 0.14em !important;
      text-transform: uppercase !important;
      margin-bottom: 0.5rem !important;
      margin-top: 1.4rem !important;
  }
  h3 {
      font-size: 0.75rem !important;
      color: #888 !important;
      letter-spacing: 0.10em !important;
      text-transform: uppercase !important;
      margin-bottom: 0.3rem !important;
  }

  /* ---- Buttons ---- */
  .stButton > button {
      background-color: #1C1F26 !important;
      color: #4A90E2 !important;
      border: 1px solid #4A90E2 !important;
      border-radius: 3px !important;
      font-family: monospace !important;
      font-size: 0.80rem !important;
      letter-spacing: 0.06em !important;
      padding: 0.4rem 1rem !important;
      transition: background 0.15s;
  }
  .stButton > button:hover {
      background-color: #4A90E2 !important;
      color: #0E1117 !important;
  }

  /* ---- Inputs ---- */
  .stTextInput input, .stNumberInput input {
      background-color: #1C1F26 !important;
      color: #EAEAEA !important;
      border: 1px solid #2A2E38 !important;
      border-radius: 3px !important;
      font-family: monospace !important;
  }

  /* ---- Metrics ---- */
  [data-testid="stMetric"] {
      background-color: #13161C;
      border: 1px solid #2A2E38;
      border-radius: 4px;
      padding: 0.6rem 0.8rem;
  }
  [data-testid="stMetricLabel"] { color: #888 !important; font-size: 0.70rem !important; }
  [data-testid="stMetricValue"] { color: #4A90E2 !important; font-size: 1.20rem !important; }

  /* ---- DataFrames ---- */
  .stDataFrame { border: 1px solid #2A2E38 !important; border-radius: 4px; }

  /* ---- Expanders ---- */
  [data-testid="stExpander"] {
      background-color: #13161C !important;
      border: 1px solid #2A2E38 !important;
      border-radius: 4px !important;
  }

  /* ---- Status banner ---- */
  .status-bar {
      background: #13161C;
      border: 1px solid #2A2E38;
      border-left: 3px solid #4A90E2;
      padding: 0.5rem 1rem;
      border-radius: 3px;
      font-size: 0.75rem;
      color: #EAEAEA;
      margin-bottom: 1rem;
      display: flex;
      gap: 2rem;
  }
  .status-item { color: #888; }
  .status-item span { color: #4A90E2; }

  /* ---- Divider ---- */
  hr { border-color: #2A2E38 !important; margin: 1rem 0 !important; }

  /* ---- Info / success / warning ---- */
  .stAlert { border-radius: 3px !important; font-size: 0.80rem !important; }
</style>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&display=swap" rel="stylesheet">
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# ANSI escape code stripper (SB3 outputs colour codes to stdout)
# ---------------------------------------------------------------------------

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[mGKHF]")

def _strip_ansi(text: str) -> str:
    """Remove ANSI terminal escape codes from a string."""
    return _ANSI_RE.sub("", text)


# ---------------------------------------------------------------------------
# Model format detection
# ---------------------------------------------------------------------------

def _detect_model_format(model_path: str) -> str:
    """
    Detect the format of a model zip file.
    
    Args:
        model_path: Path to the model .zip file
        
    Returns:
        'ppo' for Stable-Baselines3 PPO models
        'causal-rl' for Causal RL models
        'unknown' for unrecognized formats
    """
    try:
        with zipfile.ZipFile(model_path, 'r') as z:
            files = z.namelist()
            
            # Check for Stable-Baselines3 format
            if 'data' in files and 'policy.pth' in files:
                return 'ppo'
            
            # Check for Causal RL format
            elif 'discovery.pt' in files and 'scm.pt' in files:
                return 'causal-rl'
            
            else:
                return 'unknown'
    except Exception:
        return 'unknown'


# ---------------------------------------------------------------------------
# Sidebar — navigation and system status
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## STRATOS")
    st.markdown("#### Experiment Control Panel")
    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Experiment Launcher",
            "Policy Comparison",
            "Fault Analysis",
            "Training Visualization",
            "Action Distribution",
            "Experiment History",
            "Dataset Viewer",
        ],
        label_visibility="visible",
    )

    st.markdown("---")
    st.markdown("#### SYSTEM")

    # Counts of models in runs/
    model_dir = os.path.join(ROOT, "runs", "models")
    n_models = len([f for f in os.listdir(model_dir) if f.endswith(".zip")]) \
        if os.path.isdir(model_dir) else 0

    runs_dir = os.path.join(ROOT, "runs")
    n_runs = sum(1 for _, _, files in os.walk(runs_dir) if "summary.json" in files) \
        if os.path.isdir(runs_dir) else 0

    st.markdown(f"""
    <div style='font-size:0.72rem; color:#888; line-height:2.0'>
    <div>OBS SPACE &nbsp;<span style='color:#4A90E2'>Box(13,) float32</span></div>
    <div>ACTION SPACE &nbsp;<span style='color:#4A90E2'>Discrete(7)</span></div>
    <div>REWARD &nbsp;<span style='color:#4A90E2'>v1 | v2</span></div>
    <div>PROFILES &nbsp;<span style='color:#4A90E2'>low medium high storm</span></div>
    <div>MODELS &nbsp;<span style='color:#4A90E2'>{n_models}</span></div>
    <div>RUNS &nbsp;<span style='color:#4A90E2'>{n_runs}</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(
        "<div style='font-size:0.65rem; color:#444;'>STRATOS Satellite Fault Simulator</div>",
        unsafe_allow_html=True,
    )

PROFILES     = ["low", "medium", "high", "storm"]
REWARD_VERS  = ["v2", "v1"]
CONFIGS      = ["(CLI mode)", "ppo_low.yaml", "ppo_medium.yaml", "ppo_high.yaml"]


# ---------------------------------------------------------------------------
# Helper: build StratosGymEnv
# ---------------------------------------------------------------------------

def _make_env(profile: str, seed: int, reward_version: str = "v2", max_steps: int = 1000):
    from stratos.environment import (
        StratosGymEnv, FaultInjector, INTENSITY_PROFILES, RadiationProfile,
    )
    p = INTENSITY_PROFILES[profile]
    prof = RadiationProfile(
        p_seu=p.p_seu, p_latchup=p.p_latchup, p_telemetry=p.p_telemetry,
        seu_mag_range=p.seu_mag_range, latchup_drain_range=p.latchup_drain_range,
        latchup_heat_range=p.latchup_heat_range,
        telemetry_noise_max=p.telemetry_noise_max, seed=seed,
    )
    return StratosGymEnv(
        fault_injector=FaultInjector(prof),
        max_steps=max_steps,
        reward_version=reward_version,
    )


def _policy_map(seed: int):
    from stratos.research.policies import no_action_policy, heuristic_policy, make_random_policy
    return {
        "no_action": no_action_policy,
        "random":    make_random_policy(seed),
        "heuristic": heuristic_policy,
    }


# ============================================================
# PAGE: Experiment Launcher
# ============================================================

if page == "Experiment Launcher":
    st.markdown("# Experiment Launcher")

    if "is_training" not in st.session_state:
        st.session_state.is_training = False
    if "training_logs" not in st.session_state:
        st.session_state.training_logs = []
    if "training_status" not in st.session_state:
        st.session_state.training_status = None

    st.markdown("## Training Configuration")
    
    # We must use standard columns instead of a form to dynamically swap buttons
    c1, c2, c3, c4, c5 = st.columns([2, 1, 1, 1, 1])
    l_cfg  = c1.selectbox("Config file", CONFIGS, key="lf_cfg", disabled=st.session_state.is_training)
    l_prof = c2.selectbox("Radiation profile", PROFILES, index=1, key="lf_prof", disabled=st.session_state.is_training)
    l_rv   = c3.selectbox("Reward version", REWARD_VERS, key="lf_rv", disabled=st.session_state.is_training)
    l_ts   = c4.number_input("Timesteps", 1_000, 5_000_000, 100_000, 10_000, key="lf_ts", disabled=st.session_state.is_training)
    l_seed = c5.number_input("Seed", 0, 99999, 42, key="lf_seed", disabled=st.session_state.is_training)
    l_save = st.text_input("Save path (blank = auto-named)", key="lf_save",
                           value="runs/models/", disabled=st.session_state.is_training)
    
    # Button rendering
    bc1, bc2 = st.columns([1, 4])
    button_placeholder = bc1.empty()
    
    if not st.session_state.is_training:
        if button_placeholder.button("▶ Run Training", use_container_width=True):
            st.session_state.is_training = True
            st.session_state.training_logs = []
            st.session_state.training_status = None
            st.rerun()
    else:
        if button_placeholder.button("🛑 Stop Training", use_container_width=True):
            st.session_state.is_training = False
            st.rerun()

    if st.session_state.is_training:
        use_cfg = l_cfg != "(CLI mode)"
        cmd = ([sys.executable, "training/train_ppo.py",
                f"configs/{l_cfg}", "--timesteps", str(int(l_ts)),
                "--seed", str(int(l_seed)), "--reward-version", l_rv]
               if use_cfg else
               [sys.executable, "training/train_ppo.py",
                "--profile", l_prof, "--timesteps", str(int(l_ts)),
                "--seed", str(int(l_seed)), "--reward-version", l_rv])
        if l_save.strip():
            cmd += ["--save-path", l_save.strip()]
        
        # Set PYTHONPATH so subprocess can import stratos module
        env = os.environ.copy()
        env['PYTHONPATH'] = ROOT
        
        st.markdown("### Training Logs")
        status_box = st.empty()
        status_box.info("Training in progress...")
        
        log_expander = st.expander("Live Output", expanded=True)
        log_box = log_expander.empty()
        
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT, env=env
        )
        
        logs = []
        try:
            for line in iter(proc.stdout.readline, ''):
                logs.append(line)
                if len(logs) > 100:
                    logs.pop(0)
                log_box.code(_strip_ansi("".join(logs)), language=None)
                
            proc.wait()
            st.session_state.training_logs = logs
            if proc.returncode == 0:
                st.session_state.training_status = ("success", "✅ Training Complete")
            else:
                st.session_state.training_status = ("error", "❌ Training Failed")
                
            st.session_state.is_training = False
            st.rerun()
                
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
                st.session_state.training_logs = logs
                st.session_state.training_status = ("warning", "⚠️ Training Stopped by User")
                st.session_state.is_training = False

    # Display saved summary status and logs when not actively training
    if not st.session_state.is_training and st.session_state.training_status is not None:
        status_type, status_msg = st.session_state.training_status
        st.markdown("### Training Summary")
        if status_type == "success":
            st.success(status_msg)
        elif status_type == "error":
            st.error(status_msg)
        elif status_type == "warning":
            st.warning(status_msg)
            
        if st.session_state.training_logs:
            log_expander = st.expander("Last Output Logs", expanded=False)
            log_expander.code(_strip_ansi("".join(st.session_state.training_logs)), language=None)


    st.markdown("---")
    st.markdown("## Model Evaluation")

    # Re-discover models from both runs/models and root models/
    available_models = []
    
    # Check runs/models
    runs_model_dir = os.path.join(ROOT, "runs", "models")
    if os.path.exists(runs_model_dir):
        for f in sorted(os.listdir(runs_model_dir)):
            if f.endswith(".zip"):
                available_models.append(os.path.join("runs", "models", f).replace("\\", "/"))
                
    # Check root models/
    root_model_dir = os.path.join(ROOT, "models")
    if os.path.exists(root_model_dir):
        for f in sorted(os.listdir(root_model_dir)):
            if f.endswith(".zip"):
                available_models.append(os.path.join("models", f).replace("\\", "/"))
                
    # If no models found in predefined directories, provide a placeholder
    default_model = available_models[0] if available_models else "runs/models/ppo_medium_v2_seed42.zip"

    with st.form("eval_form"):
        ec1, ec2, ec3, ec4 = st.columns([3, 1, 1, 1])
        # Use a combobox-like approach by providing a selectbox but allowing an override text input
        st.markdown("<small style='color:#888;'>Select an existing model or toggle 'Custom Path' to enter one manually:</small>", unsafe_allow_html=True)
        use_custom_path = st.checkbox("Enter Custom Path")
        
        if use_custom_path:
            e_path_input = ec1.text_input("Custom Model Path", value=default_model, key="e_path_custom", help="Enter path to .zip file relative to repository root")
            e_path = e_path_input
        else:
            e_path_select = ec1.selectbox("Select Model", available_models if available_models else [default_model], key="e_path_sel")
            e_path = e_path_select
            
        e_eps  = ec2.number_input("Episodes", 1, 500, 20, key="e_eps")
        e_prof = ec3.selectbox("Profile", PROFILES, index=2, key="e_prof")
        e_rv   = ec4.selectbox("Reward version", REWARD_VERS, key="e_rv")
        do_eval = st.form_submit_button("Run Evaluation", use_container_width=True)

    if do_eval:
        mf = e_path.removesuffix(".zip") + ".zip"
        if not os.path.exists(os.path.join(ROOT, mf)):
            st.error(f"Model not found: {mf}")
        else:
            # Detect model format
            model_format = _detect_model_format(os.path.join(ROOT, mf))
            
            # Select appropriate evaluation script
            if model_format == 'ppo':
                eval_script = "training/evaluate_rl_policy.py"
                st.info(f"Detected format: Stable-Baselines3 PPO")
            elif model_format == 'causal-rl':
                eval_script = "training/evaluate_causal_rl.py"
                st.info(f"Detected format: Causal RL")
            else:
                st.error(f"Unknown model format. Model must be either Stable-Baselines3 PPO or Causal RL.")
                st.stop()
            
            cmd = [sys.executable, eval_script,
                   "--model-path", e_path.removesuffix(".zip"),
                   "--radiation-profile", e_prof,
                   "--episodes", str(int(e_eps)),
                   "--reward-version", e_rv]
            
            # Set PYTHONPATH so subprocess can import stratos module
            env = os.environ.copy()
            env['PYTHONPATH'] = ROOT
            
            with st.spinner(f"Evaluating {model_format.upper()} model..."):
                res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, env=env)
            
            if res.returncode == 0:
                st.success("Evaluation complete.")
                # Strip ANSI codes from output for cleaner display
                stdout_clean = _strip_ansi(res.stdout)
                st.code(stdout_clean, language=None)
            else:
                st.error("Evaluation failed.")
                stderr_clean = _strip_ansi(res.stderr)
                st.code(stderr_clean, language=None)
                # Also show stdout for debugging
                if res.stdout:
                    st.code(_strip_ansi(res.stdout), language=None)


# ============================================================
# PAGE: Policy Comparison
# ============================================================

elif page == "Policy Comparison":
    st.markdown("# Policy Comparison")

    st.markdown("## Run Baseline Comparison")
    with st.form("compare_form"):
        cc1, cc2, cc3, cc4 = st.columns(4)
        c_prof = cc1.selectbox("Radiation profile", PROFILES, index=1, key="c_prof")
        c_rv   = cc2.selectbox("Reward version", REWARD_VERS, key="c_rv")
        c_eps  = cc3.number_input("Episodes per policy", 1, 500, 30, key="c_eps")
        c_seed = cc4.number_input("Seed", 0, 99999, 42, key="c_seed")
        c_name = st.text_input("Experiment name", value="baseline_comparison", key="c_name")
        do_cmp = st.form_submit_button("Run Comparison", use_container_width=True)

    if do_cmp:
        import pandas as pd
        from stratos.research.experiments import ExperimentRunner
        with st.spinner("Running no_action / random / heuristic..."):
            env = _make_env(c_prof, int(c_seed), c_rv)
            runner = ExperimentRunner(env, base_dir=os.path.join(ROOT, "runs"), fmt="csv")
            results = runner.run_comparison(
                experiment_name=c_name,
                policies=_policy_map(int(c_seed)),
                n_episodes=int(c_eps), seed=int(c_seed),
                extra={"reward_version": c_rv, "radiation_profile": c_prof},
            )
        rows = [{
            "Policy":         n,
            "Mean Survival":  round(s.mean_survival, 1),
            "Failure Rate":   f"{s.failure_rate:.1%}",
            "Avg Reward":     round(s.avg_total_reward, 2),
            "Fault Recovery": f"{s.fault_recovery_rate:.1%}",
            "Energy Usage":   round(s.energy_usage, 3),
        } for n, s in results.items()]
        st.success(f"Saved to runs/{c_name}/")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.markdown("## Mean Survival by Policy")
        st.bar_chart(
            pd.DataFrame({"Mean Survival": {n: s.mean_survival for n, s in results.items()}})
        )

    st.markdown("---")
    st.markdown("## Load Saved Comparison")
    comp_path = st.text_input(
        "Comparison JSON path", value="runs/baseline_comparison/comparison.json", key="load_comp"
    )
    if st.button("Load Comparison", key="btn_load_comp"):
        full = os.path.join(ROOT, comp_path)
        if os.path.exists(full):
            import pandas as pd
            with open(full) as f:
                data = json.load(f)
            rows = [{
                "Policy":         n,
                "Mean Survival":  round(s.get("mean_survival", 0), 1),
                "Failure Rate":   f"{s.get('failure_rate', 0):.1%}",
                "Avg Reward":     round(s.get("avg_total_reward", 0), 2),
                "Fault Recovery": f"{s.get('fault_recovery_rate', 0):.1%}",
                "Energy Usage":   round(s.get("energy_usage", 0), 3),
            } for n, s in data.items()]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.markdown("## Mean Survival by Policy")
            st.bar_chart(
                pd.DataFrame({"Mean Survival": {r["Policy"]: r["Mean Survival"] for r in rows}})
            )
        else:
            st.warning(f"File not found: {full}")


# ============================================================
# PAGE: Fault Analysis
# ============================================================

elif page == "Fault Analysis":
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go
    
    st.markdown("# Fault Analysis")
    st.markdown("Visual analysis of subsystem fault behavior and recovery performance during STRATOS experiments.")
    st.markdown("---")
    
    # 1. Selection Controls
    col1, col2, col3 = st.columns(3)
    
    runs_dir = os.path.join(ROOT, "runs")
    if not os.path.exists(runs_dir):
        st.warning("No runs directory found.")
    else:
        # Get experiments
        experiments = [d for d in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, d)) and d != "models"]
        if not experiments:
            st.warning("No experiments found.")
        else:
            sel_exp = col1.selectbox("Experiment", sorted(experiments), key="fa_exp")
            
            exp_dir = os.path.join(runs_dir, sel_exp)
            timestamps = [d for d in os.listdir(exp_dir) if os.path.isdir(os.path.join(exp_dir, d))]
            
            if not timestamps:
                st.warning("No runs found for this experiment.")
            else:
                sel_ts = col2.selectbox("Timestamp", sorted(timestamps, reverse=True), key="fa_ts")
                
                ts_dir = os.path.join(exp_dir, sel_ts)
                policies = [d for d in os.listdir(ts_dir) if os.path.isdir(os.path.join(ts_dir, d))]
                
                if not policies:
                    st.warning("No policies found for this run.")
                else:
                    sel_pol = col3.selectbox("Policy", sorted(policies), key="fa_pol")
                    
                    dataset_path = os.path.join(ts_dir, sel_pol, "dataset.csv")
                    
                    if not os.path.exists(dataset_path):
                        st.warning(f"Dataset not found: {dataset_path}")
                    else:
                        @st.cache_data(show_spinner=False)
                        def load_fault_dataset(path):
                            return pd.read_csv(path)
                            
                        with st.spinner("Loading dataset..."):
                            df = load_fault_dataset(dataset_path)
                            
                        st.markdown("### Filters")
                        f_col1, f_col2 = st.columns(2)
                        
                        episodes = sorted(df["episode_id"].unique())
                        sel_eps = f_col1.multiselect("Episodes (Default: All)", episodes, default=[])
                        
                        FAULT_FLAGS = [
                            "obs_seu_flag", "obs_latchup_flag", "obs_thermal_fault_flag", 
                            "obs_memory_fault_flag", "obs_power_fault_flag"
                        ]
                        FAULT_NAMES = [f.replace("obs_", "").replace("_flag", "").upper() for f in FAULT_FLAGS]
                        
                        sel_faults = f_col2.multiselect("Fault Types (Default: All)", FAULT_NAMES, default=[])
                        
                        # Apply filters
                        filtered_df = df.copy()
                        if sel_eps:
                            filtered_df = filtered_df[filtered_df["episode_id"].isin(sel_eps)]
                            
                        # Ensure dataset is sorted sequentially
                        filtered_df = filtered_df.sort_values(["episode_id", "step"]).reset_index(drop=True)
                        
                        if len(filtered_df) == 0:
                            st.warning("No data matches the selected filters.")
                        else:
                            st.markdown("---")
                            
                            # Analytics Row 1
                            r1c1, r1c2 = st.columns(2)
                            
                            # Chart 1: Fault Type Frequency
                            if "fault_type" in filtered_df.columns:
                                fault_counts = filtered_df["fault_type"].value_counts().reset_index()
                                fault_counts.columns = ["Fault Type", "Count"]
                                # Filter if specific faults requested
                                if sel_faults:
                                    fault_counts = fault_counts[fault_counts["Fault Type"].isin(sel_faults)]
                                    
                                fig_freq = px.bar(
                                    fault_counts, x="Fault Type", y="Count", 
                                    title="Fault Type Frequency",
                                    color_discrete_sequence=["#4A90E2"]
                                )
                                fig_freq.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#EAEAEA")
                                r1c1.plotly_chart(fig_freq, use_container_width=True)
                            
                            # Chart 2: Fault Recovery Rate
                            recovery_rates = []
                            for i, flag in enumerate(FAULT_FLAGS):
                                fname = FAULT_NAMES[i]
                                if sel_faults and fname not in sel_faults:
                                    continue
                                    
                                if flag in filtered_df.columns:
                                    # Active faults at t
                                    active_t = filtered_df[flag] > 0.5
                                    # Shifted by -1 to get state at t+1 (grouped by episode)
                                    active_t1 = filtered_df.groupby("episode_id")[flag].shift(-1) > 0.5
                                    
                                    # Recovery occurs if active at t, and NOT active at t+1
                                    recovered = active_t & ~active_t1
                                    
                                    total_faults = active_t.sum()
                                    if total_faults > 0:
                                        rate = recovered.sum() / total_faults
                                        recovery_rates.append({"Fault Type": fname, "Recovery Rate": rate})
                                        
                            if recovery_rates:
                                rec_df = pd.DataFrame(recovery_rates)
                                fig_rec = px.bar(
                                    rec_df, x="Fault Type", y="Recovery Rate", 
                                    title="Fault Recovery Rate (t -> t+1)",
                                    color_discrete_sequence=["#50C878"]
                                )
                                fig_rec.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#EAEAEA", yaxis_tickformat=".0%")
                                r1c2.plotly_chart(fig_rec, use_container_width=True)
                            else:
                                r1c2.info("No fault recovery events detected for selected filters.")
                                
                            st.markdown("---")
                            
                            # Analytics Row 2
                            r2c1, r2c2 = st.columns(2)
                            
                            # Chart 3: Fault Cascade Heatmap (3-step window)
                            cascade_matrix = pd.DataFrame(0, index=FAULT_NAMES, columns=FAULT_NAMES)
                            
                            # Build cascading relationships
                            for ep_id, ep_df in filtered_df.groupby("episode_id"):
                                # Ensure sequential
                                ep_df = ep_df.sort_values("step")
                                
                                for i, src_flag in enumerate(FAULT_FLAGS):
                                    src_name = FAULT_NAMES[i]
                                    if sel_faults and src_name not in sel_faults: continue
                                    
                                    if src_flag not in ep_df.columns: continue
                                    
                                    # Find indices where fault triggers (0 -> 1)
                                    is_active = ep_df[src_flag] > 0.5
                                    triggers = is_active & ~is_active.shift(1, fill_value=False)
                                    
                                    trigger_indices = ep_df.index[triggers].tolist()
                                    
                                    for idx in trigger_indices:
                                        # Window: next 3 steps
                                        window_end = min(idx + 3, ep_df.index.max())
                                        if idx >= window_end: continue
                                        
                                        window_df = ep_df.loc[idx+1:window_end]
                                        
                                        for j, tgt_flag in enumerate(FAULT_FLAGS):
                                            tgt_name = FAULT_NAMES[j]
                                            if src_name == tgt_name: continue # Skip self
                                            if tgt_flag not in window_df.columns: continue
                                            
                                            # If target triggers in window
                                            tgt_is_active = window_df[tgt_flag] > 0.5
                                            tgt_triggers = tgt_is_active & ~tgt_is_active.shift(1, fill_value=False)
                                            if tgt_triggers.any():
                                                cascade_matrix.loc[src_name, tgt_name] += 1
                                                
                            fig_casc = px.imshow(
                                cascade_matrix, 
                                labels=dict(x="Resulting Fault", y="Trigger Fault", color="Count"),
                                x=cascade_matrix.columns, y=cascade_matrix.index,
                                title="Fault Cascade Heatmap (3-step window)",
                                color_continuous_scale="Viridis"
                            )
                            fig_casc.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#EAEAEA")
                            r2c1.plotly_chart(fig_casc, use_container_width=True)
                            
                            # Chart 4: Fault Timeline
                            # Select first episode if none selected to avoid massive overplotting
                            target_ep = sel_eps[0] if sel_eps else episodes[0]
                            ep_df = filtered_df[filtered_df["episode_id"] == target_ep].copy()
                            
                            timeline_data = []
                            for i, flag in enumerate(FAULT_FLAGS):
                                fname = FAULT_NAMES[i]
                                if sel_faults and fname not in sel_faults: continue
                                if flag in ep_df.columns:
                                    # Offset Y slightly for each fault to stack lines cleanly
                                    offset_y = ep_df[flag] * 0.8 + (i * 1.0)
                                    
                                    # create dataframe for plotting
                                    temp = pd.DataFrame({
                                        "step": ep_df["step"],
                                        "value": offset_y,
                                        "Fault Type": fname
                                    })
                                    # Only plot points where fault is active or exactly 1 step before/after for line continuity
                                    active = ep_df[flag] > 0.5
                                    mask = active | active.shift(1, fill_value=False) | active.shift(-1, fill_value=False)
                                    temp.loc[~mask, "value"] = None # Break line
                                    
                                    timeline_data.append(temp)
                                    
                            if timeline_data:
                                tl_df = pd.concat(timeline_data)
                                
                                fig_tl = go.Figure()
                                
                                for fname in tl_df["Fault Type"].unique():
                                    f_data = tl_df[tl_df["Fault Type"] == fname]
                                    fig_tl.add_trace(go.Scatter(
                                        x=f_data["step"], y=f_data["value"],
                                        mode="lines", name=fname,
                                        connectgaps=False # Ensure lines break when fault clears
                                    ))
                                
                                fig_tl.update_layout(
                                    title=f"Fault Timeline Viewer (Episode {target_ep})",
                                    xaxis_title="Step",
                                    yaxis_title="Fault Track",
                                    yaxis=dict(showticklabels=False), # Hide numeric Y axis as it's stacked
                                    plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)", font_color="#EAEAEA"
                                )
                                r2c2.plotly_chart(fig_tl, use_container_width=True)
                            else:
                                r2c2.info(f"No active faults in Episode {target_ep}.")


# ============================================================
# PAGE: Training Visualization
# ============================================================

elif page == "Training Visualization":
    st.markdown("# Training Visualization")
    st.markdown("Load a dataset CSV to plot reward and survival curves per episode.")

    viz_path = st.text_input(
        "Dataset CSV path",
        value="runs/baseline_comparison/heuristic/dataset.csv",
        key="viz_path",
    )
    viz_smooth = st.slider("Smoothing window (episodes)", 1, 50, 5, key="viz_smooth")

    if st.button("Load and Plot", key="btn_viz"):
        import pandas as pd
        full = os.path.join(ROOT, viz_path)
        if not os.path.exists(full):
            st.warning(f"File not found: {full}")
        elif not {"episode_id", "step", "reward"}.issubset(
            pd.read_csv(full, nrows=0).columns
        ):
            st.error("CSV missing required columns: episode_id, step, reward")
        else:
            df = pd.read_csv(full)
            ep = df.groupby("episode_id").agg(
                total_reward=("reward", "sum"),
                survival=("step", "max"),
            ).reset_index()
            ep["reward_smooth"]   = ep["total_reward"].rolling(viz_smooth, min_periods=1).mean()
            ep["survival_smooth"] = ep["survival"].rolling(viz_smooth, min_periods=1).mean()

            mc1, mc2, mc3 = st.columns(3)
            mc1.metric("Mean Reward",   f"{ep['total_reward'].mean():.2f}")
            mc2.metric("Mean Survival", f"{ep['survival'].mean():.1f} steps")
            mc3.metric("Episodes",      str(len(ep)))

            st.markdown("## Reward per Episode")
            st.line_chart(ep.set_index("episode_id")[["total_reward", "reward_smooth"]])

            st.markdown("## Survival Steps per Episode")
            st.line_chart(ep.set_index("episode_id")[["survival", "survival_smooth"]])


# ============================================================
# PAGE: Action Distribution
# ============================================================

elif page == "Action Distribution":
    st.markdown("# Action Distribution")

    act_path = st.text_input(
        "Dataset CSV path",
        value="runs/baseline_comparison/heuristic/dataset.csv",
        key="act_path",
    )

    if st.button("Analyse", key="btn_act"):
        import pandas as pd
        full = os.path.join(ROOT, act_path)
        if not os.path.exists(full):
            st.warning(f"File not found: {full}")
        else:
            df = pd.read_csv(full)
            if "action" not in df.columns:
                st.error("CSV must contain an 'action' column.")
            else:
                from stratos.environment.actions import ActionType
                action_counts = df["action"].value_counts().sort_index()
                labels = {}
                for idx in action_counts.index:
                    try:    labels[idx] = ActionType(int(idx)).name
                    except: labels[idx] = str(idx)

                chart_df = pd.DataFrame({
                    "Action":   [labels.get(i, str(i)) for i in action_counts.index],
                    "Count":    action_counts.values,
                    "Fraction": action_counts.values / action_counts.sum(),
                }).set_index("Action")

                st.markdown("## Action Usage — Step Count")
                st.bar_chart(chart_df["Count"])

                st.markdown("## Action Fractions")
                st.dataframe(
                    chart_df.style.format({"Fraction": "{:.1%}", "Count": "{:,}"}),
                    use_container_width=True,
                )

                # Multi-policy sibling comparison
                parent = os.path.dirname(full)
                grand  = os.path.dirname(parent)
                siblings = [
                    (d, os.path.join(grand, d, "dataset.csv"))
                    for d in os.listdir(grand)
                    if os.path.exists(os.path.join(grand, d, "dataset.csv"))
                    and os.path.join(grand, d, "dataset.csv") != full
                ]
                if siblings:
                    st.markdown("---")
                    st.markdown("## Multi-Policy Comparison")
                    rows = []
                    for pol_name, sib_path in siblings:
                        sdf = pd.read_csv(sib_path)
                        if "action" in sdf.columns:
                            sc = sdf["action"].value_counts(normalize=True)
                            row = {"Policy": pol_name}
                            for idx in sc.index:
                                try:    lbl = ActionType(int(idx)).name
                                except: lbl = str(idx)
                                row[lbl] = f"{sc[idx]:.1%}"
                            rows.append(row)
                    if rows:
                        st.dataframe(
                            pd.DataFrame(rows).set_index("Policy"),
                            use_container_width=True,
                        )


# ============================================================
# PAGE: Experiment History
# ============================================================

elif page == "Experiment History":
    st.markdown("# Experiment History")

    runs_root = st.text_input("Runs directory", value="runs", key="hist_root")

    if st.button("Refresh", key="btn_hist"):
        import pandas as pd
        full_root = os.path.join(ROOT, runs_root)
        if not os.path.isdir(full_root):
            st.warning(f"Directory not found: {full_root}")
        else:
            rows = []
            for dirpath, _, filenames in os.walk(full_root):
                if "summary.json" in filenames:
                    try:
                        with open(os.path.join(dirpath, "summary.json")) as f:
                            s = json.load(f)
                        rows.append({
                            "Run":            os.path.relpath(dirpath, full_root),
                            "Policy":         s.get("policy_name", "?"),
                            "Episodes":       s.get("n_episodes", "?"),
                            "Mean Survival":  round(s.get("mean_survival", 0), 1),
                            "Failure Rate":   f"{s.get('failure_rate', 0):.1%}",
                            "Avg Reward":     round(s.get("avg_total_reward", 0), 2),
                            "Fault Recovery": f"{s.get('fault_recovery_rate', 0):.1%}",
                            "Energy Usage":   round(s.get("energy_usage", 0), 3),
                            "Timestamp":      s.get("timestamp", "?")[:19],
                        })
                    except Exception as e:
                        rows.append({
                            "Run": os.path.relpath(dirpath, full_root),
                            "Policy": f"[error: {e}]",
                        })

            if rows:
                df = pd.DataFrame(rows)
                st.success(f"{len(rows)} completed run(s) found.")

                mc1, mc2 = st.columns(2)
                mc1.metric("Total Runs", len(rows))
                mc2.metric("Unique Policies",
                           df["Policy"].nunique() if "Policy" in df.columns else "?")

                st.markdown("## Run Table")
                st.dataframe(df, use_container_width=True, hide_index=True)

                if "Mean Survival" in df.columns and len(df) > 1:
                    st.markdown("## Mean Survival by Run")
                    st.bar_chart(df.set_index("Run")["Mean Survival"])
            else:
                st.info("No completed runs found (no summary.json files in runs/).")


# ============================================================
# PAGE: Dataset Viewer
# ============================================================

elif page == "Dataset Viewer":
    st.markdown("# Dataset Viewer")

    ds_path  = st.text_input(
        "Dataset CSV path",
        value="runs/baseline_comparison/heuristic/dataset.csv",
        key="ds_path",
    )
    max_rows = st.slider("Preview rows", 10, 500, 50, key="ds_rows")

    if st.button("Load Dataset", key="btn_ds"):
        import pandas as pd
        full = os.path.join(ROOT, ds_path)
        if not os.path.exists(full):
            st.warning(f"File not found: {full}")
        else:
            df = pd.read_csv(full)
            size_kb = os.path.getsize(full) / 1024

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Rows",     f"{len(df):,}")
            mc2.metric("Columns",  str(len(df.columns)))
            mc3.metric("Episodes", str(df["episode_id"].nunique())
                       if "episode_id" in df.columns else "?")
            mc4.metric("Size",     f"{size_kb:.1f} KB")

            st.markdown("## Preview")
            st.dataframe(df.head(max_rows), use_container_width=True, hide_index=True)

            st.markdown("## Column Statistics")
            num_cols = df.select_dtypes("number").columns.tolist()
            if num_cols:
                st.dataframe(
                    df[num_cols].describe().T.round(4),
                    use_container_width=True,
                )

            meta_path = full.replace("dataset.csv", "metadata.json")
            if os.path.exists(meta_path):
                st.markdown("## Metadata")
                with st.expander("View metadata.json"):
                    with open(meta_path) as f:
                        st.json(json.load(f))
