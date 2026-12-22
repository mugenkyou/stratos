> **Historical document.** It describes the project before STRATOS and TITAN were
> combined, and is kept as a record. Paths, action counts and results may not match
> the current code. See [the history index](README.md) and the [main README](../../README.md).

# STRATOS Quickstart Guide

This guide describes how to run the STRATOS simulation environment, launch training experiments, and visualize results using the research dashboard.

---

## 1. Launch the Dashboard (Recommended)

The easiest way to interact with STRATOS is via the Streamlit dashboard.

```bash
# From the root of the stratos-environment directory
streamlit run stratos/ui/control_panel.py
```

### Dashboard Pages:
1.  **Experiment Launcher**: Start new PPO training runs or evaluate existing models.
2.  **Policy Comparison**: Compare baseline policies (No Action, Random, Heuristic) vs trained RL agents.
3.  **Training Visualization**: View training curves (Reward & Survival) from generated datasets.
4.  **Action Distribution**: Analyze which recovery actions the agent is prioritizing.
5.  **Experiment History**: Scan the `runs/` directory for all historical experiment summaries.
6.  **Dataset Viewer**: Preview raw 41-column transition data and telemetry statistics.

---

## 2. Verify the Environment

Run the full test suite (397 tests) to ensure physics and RL interfaces are functioning correctly.

```bash
# Ensure you are in the root directory
set PYTHONPATH=.
pytest tests/
```

---

## 3. Train your first RL Agent

You can train a PPO agent via the **Experiment Launcher** in the UI, or use the Command Line Interface (CLI).

### Using the CLI
```bash
# Train using a medium radiation profile and Reward v2
python training/train_ppo.py --profile medium --reward-version v2 --timesteps 100000 --seed 42
```
*   **Model Save Path**: `runs/models/ppo_medium_v2_seed42.zip`
*   **Logs**: Training output is visible in the terminal and the Dashboard.

---

## 4. Evaluate and Benchmark

Benchmark your trained agent against the built-in heuristic baselines.

```bash
python training/evaluate_rl_policy.py \
    --model-path runs/models/ppo_medium_v2_seed42 \
    --radiation-profile high \
    --reward-version v2 \
    --episodes 50
```

---

## 5. Dataset Structure

STRATOS uses a robust, reproducible directory structure for all experiment outputs.

Each execution produces a unique timestamped folder:
`runs/<experiment_name>/<YYYY_MM_DD_HH_MM_SS>/<policy_name>/`

### Key Files:
*   `dataset.csv`: 41-column Markov transition records (s, a, r, s', info).
*   `metadata.json`: Full configuration of the environment and policy at run-time.
*   `summary.json`: High-level metrics (Mean Survival, Failure Rate, etc.).

---

## Next Steps
For a deep dive into the 41-column dataset schema and internal physics, see [ARCHITECTURE.md](./ARCHITECTURE.md).
