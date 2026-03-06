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
        
        st.markdown("### Training Logs")
        status_box = st.empty()
        status_box.info("Training in progress...")
        
        log_expander = st.expander("Live Output", expanded=True)
        log_box = log_expander.empty()
        
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT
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

    # Re-discover models
    model_dir = os.path.join(ROOT, "runs", "models")
    available_models = []
    if os.path.exists(model_dir):
        for f in sorted(os.listdir(model_dir)):
            if f.endswith(".zip"):
                available_models.append(os.path.join("runs", "models", f).replace("\\", "/"))
    if not available_models:
        available_models = ["runs/models/ppo_medium_v2_seed42"]

    with st.form("eval_form"):
        ec1, ec2, ec3, ec4 = st.columns([3, 1, 1, 1])
        e_path = ec1.selectbox("Select Model", available_models, key="e_path")
        e_eps  = ec2.number_input("Episodes", 1, 500, 20, key="e_eps")
        e_prof = ec3.selectbox("Profile", PROFILES, index=2, key="e_prof")
        e_rv   = ec4.selectbox("Reward version", REWARD_VERS, key="e_rv")
        do_eval = st.form_submit_button("Run Evaluation", use_container_width=True)

    if do_eval:
        mf = e_path.removesuffix(".zip") + ".zip"
        if not os.path.exists(os.path.join(ROOT, mf)):
            st.warning(f"Model not found: {mf}")
        else:
            cmd = [sys.executable, "training/evaluate_rl_policy.py",
                   "--model-path", e_path.removesuffix(".zip"),
                   "--radiation-profile", e_prof,
                   "--episodes", str(int(e_eps)),
                   "--reward-version", e_rv]
            with st.spinner("Evaluating..."):
                res = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
            if res.returncode == 0:
                st.success("Evaluation complete.")
                st.code(res.stdout, language=None)
            else:
                st.error("Evaluation failed.")
                st.code(res.stderr, language=None)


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
