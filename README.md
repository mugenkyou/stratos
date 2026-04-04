# STRATOS — Satellite Fault Recovery Simulator

> **License: Proprietary — All Rights Reserved.**
> This software may not be used, copied, modified, or distributed without explicit written permission from the author. See [LICENSE](./LICENSE) for full terms.

A structured simulation framework for studying radiation-induced fault recovery in satellite subsystems. STRATOS provides a complete pipeline from physics simulation through reinforcement learning training, policy benchmarking, and reproducible experiment management.

> **Current status: Phase 6 — Complete**
> Environment + 5 fault types + 7 actions + 13D obs + reward_v2 + PPO training + experiment pipeline + developer dashboard.

---

## System Architecture

```
Physics Simulation          stratos/environment/state_model.py
        |
Radiation Fault Model       stratos/environment/fault_injection.py
        |
Recovery Action Layer       stratos/environment/actions.py
        |
Gym RL Interface            stratos/environment/gym_env.py
        |
Reward Modules              stratos/rewards/reward_v1.py  |  reward_v2.py
        |
Dataset Generator           stratos/research/dataset/trajectory_logger.py
        |
Experiment Runner           stratos/research/experiments/experiment_runner.py
        |
Baseline Policies           stratos/research/policies/baselines.py
        |
RL Training                 training/train_ppo.py
        |
RL Evaluation               training/evaluate_rl_policy.py
        |
Developer Dashboard         stratos/ui/control_panel.py
```

---

## Project Structure

```
stratos-environment/
|
+-- stratos/
|   +-- environment/            Physics + RL interface
|   |   +-- state_model.py      Subsystem state + causal transitions
|   |   +-- fault_injection.py  5 fault types, state-dependent probabilities
|   |   +-- actions.py          7 discrete recovery actions + ACTION_COSTS
|   |   +-- stratos_env.py      Core simulation loop
|   |   +-- gym_env.py          Gymnasium-compatible wrapper (reward_version)
|   |
|   +-- rewards/                Pluggable reward modules
|   |   +-- reward_v1.py        Baseline survival reward
|   |   +-- reward_v2.py        Multi-objective research reward
|   |
|   +-- research/               Research tools and baseline policies
|   |   +-- dataset/            Trajectory logging + export
|   |   |   +-- trajectory_logger.py   TrajectoryLogger + DatasetBuilder
|   |   |   +-- experiment_metadata.py Experiment config capture -> JSON
|   |   |
|   |   +-- experiments/        Structured experiment execution
|   |   |   +-- experiment_runner.py   ExperimentRunner + EvaluationSummary
|   |   |
|   |   +-- policies/           Baseline reference policies
|   |       +-- baselines.py        no_action, random, heuristic
|   |
|   +-- ui/                     Research dashboard
|       +-- control_panel.py    6-page Streamlit dashboard (sidebar nav)
|
+-- training/                   RL training + evaluation scripts
|   +-- train_ppo.py            PPO training (CLI + YAML, --reward-version, --profile storm)
|   +-- evaluate_model.py       Single-model evaluation
|   +-- evaluate_rl_policy.py   PPO vs 4 baselines benchmark
|   +-- configs/
|       +-- ppo_low.yaml
|       +-- ppo_medium.yaml
|       +-- ppo_high.yaml
|
+-- tests/                      394 tests across all phases (gitignored)
+-- runs/                       Experiment outputs (gitignored)
+-- models/                     Completed model weights (tracked in Git)
+-- .streamlit/config.toml      Dark theme configuration
+-- README.md
+-- ARCHITECTURE.md
+-- system-arch.md
+-- context.md
+-- .gitignore
```

---

## Installation

```bash
git clone https://github.com/mugenkyou/stratos-environment
cd stratos-environment
pip install numpy pandas gymnasium stable-baselines3 streamlit pyyaml pyarrow pytest
```

---

## MDP Definition

| Property | Value |
|---|---|
| State space | R^13 (Box, float32, normalised [0,1]) |
| Action space | Discrete(7) |
| Reward | reward_v2 multi-objective (default) or reward_v1 baseline |
| Gamma | 0.99 |

---

## Observation Space (13D)

| Index | Variable | Description |
|---|---|---|
| 0 | `battery_soc` | Battery state of charge |
| 1 | `cpu_temperature` | CPU thermal state |
| 2 | `power_temperature` | Power unit thermal state |
| 3 | `cpu_load` | Processing load |
| 4 | `current_draw` | Power consumption |
| 5 | `memory_integrity` | Memory health |
| 6 | `signal_stability` | Comms link quality |
| 7 | `seu_flag` | SEU fault active (0/1) |
| 8 | `latchup_flag` | Latch-up fault active (0/1) |
| 9 | `thermal_fault_flag` | Thermal runaway active (0/1) |
| 10 | `memory_fault_flag` | Memory fault active (0/1) |
| 11 | `power_fault_flag` | Power distribution fault active (0/1) |
| 12 | `radiation_intensity` | Radiation profile intensity |

---

## Recovery Actions (7)

| ID | Action | Cost | Use when |
|---|---|---|---|
| 0 | `NO_ACTION` | 0.0 | Nominal |
| 1 | `SUBSYSTEM_RESET` | 0.5 | Fault active |
| 2 | `MEMORY_SCRUB` | 0.4 | SEU / memory fault |
| 3 | `LOAD_SHEDDING` | 0.3 | High load / current |
| 4 | `POWER_CYCLE` | 0.8 | Latch-up / power fault |
| 5 | `THERMAL_THROTTLING` | 0.2 | High temperature |
| 6 | `ISOLATE_SUBSYSTEM` | 1.0 | Cascading failure |

---

## Radiation Profiles

| Profile | SEU prob | Latch-up prob | Typical survival |
|---|---|---|---|
| `low` | 0.02 | 0.01 | ~200 steps |
| `medium` | 0.06 | 0.03 | ~120 steps |
| `high` | 0.12 | 0.06 | ~51 steps |
| `storm` | 0.30+ | 0.15+ | ~20 steps |

---

## Reward Functions

### reward_v1 (baseline)
```
R = +1.0 (survival) - action_cost - 50.0 (on failure)
```

### reward_v2 (default, research-grade)
```
R = 1.0·uptime - 2.0·fault_severity - 0.3·energy_usage
      - 1.5·recovery_latency - 0.1·action_cost  [- 50 on failure]
```
All components normalised to [0, 1]. Non-terminal range: [-3.5, +1].

---

## Quick Start

### 1. Run the simulation

```python
from stratos.environment import StratosEnv, FaultInjector, INTENSITY_PROFILES

env = StratosEnv(fault_injector=FaultInjector(INTENSITY_PROFILES["medium"]))
history = env.run(max_steps=1000)
print(f"Survived: {env.step_count} steps")
```

### 2. Gymnasium interface

```python
from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES

env = StratosGymEnv(
    fault_injector=FaultInjector(INTENSITY_PROFILES["medium"]),
    reward_version="v2",   # or "v1"
)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(0)
```

### 3. Train a PPO agent

```bash
# Via YAML config (recommended — fully reproducible)
python training/train_ppo.py configs/ppo_medium.yaml

# Via CLI
python training/train_ppo.py --profile medium --reward-version v2 --timesteps 200000 --seed 42
# Saves to: runs/models/ppo_medium_v2_seed42.zip
```

### 4. Evaluate and benchmark

```bash
python training/evaluate_rl_policy.py \
    --model-path runs/models/ppo_medium_v2_seed42 \
    --radiation-profile high \
    --reward-version v2 \
    --episodes 50 \
    --experiment-name rl_vs_baselines
```

Output table shows: Mean Survival, Failure Rate, Avg Reward, Fault Recovery Rate, Energy Usage.

### 5. Run baseline comparison

```python
from stratos.research.experiments import ExperimentRunner
from stratos.research.policies import no_action_policy, heuristic_policy, make_random_policy

runner = ExperimentRunner(env, base_dir="runs", fmt="csv")
results = runner.run_comparison(
    experiment_name="baseline_comparison",
    policies={
        "no_action":  no_action_policy,
        "random":     make_random_policy(seed=42),
        "heuristic":  heuristic_policy,
    },
    n_episodes=50, seed=42,
)
for name, s in results.items():
    print(f"{name}: mean_survival={s.mean_survival:.1f}  fault_recovery={s.fault_recovery_rate:.1%}")
```

### 6. Developer control panel

```bash
streamlit run stratos/ui/control_panel.py
# Opens at http://localhost:8501
```

Six pages: Experiment Launcher, Policy Comparison, Training Visualization, Action Distribution, Experiment History, Dataset Viewer.

---

## Experiment Output Structure

```
runs/
+-- models/
|   +-- ppo_medium_v2_seed42.zip
+-- <experiment_name>/
    +-- <timestamp>/
        +-- no_action/   dataset.csv  metadata.json  summary.json
        +-- random/      dataset.csv  metadata.json  summary.json
        +-- heuristic/   dataset.csv  metadata.json  summary.json
        +-- ppo_agent/   dataset.csv  metadata.json  summary.json
    +-- comparison.json  (for vs baseline runs)
```

> **Testing your own algorithms?**
> See the [Custom Agent Integration Guide](./CUSTOM_AGENTS.md) to learn how to hook your own RL models into the STRATOS `ExperimentRunner` and visualize them on the dashboard!

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| `mean_survival` | Average steps per episode |
| `median_survival` | Median steps |
| `failure_rate` | Fraction of episodes ending in failure |
| `avg_total_reward` | Mean total reward per episode |
| `avg_step_reward` | Mean per-step reward |
| `fault_recovery_rate` | Fraction of fault steps followed by a clean step |
| `energy_usage` | Mean `obs_current_draw` across all steps |
| `action_distribution` | Fraction of steps per action |

---

## PPO Hyperparameters

| Parameter | Default |
|---|---|
| Policy | MlpPolicy |
| Learning rate | 3e-4 |
| Gamma | 0.99 |
| n_steps | 2048 |
| Batch size | 64 |
| n_epochs | 10 |
| GAE lambda | 0.95 |
| Clip range | 0.2 |
| Entropy coef | 0.01 |

---

## Running Tests

```bash
python -m pytest tests/
# 397 passed in ~10s
```

Tests cover: physics correctness, fault injection, action mechanics, gym API compliance, SB3 compatibility, dataset export, experiment runner, reward_v1/v2 components, all 5 fault types, v1/v2 switching.

---

## Roadmap

| Phase | Description | Status |
|---|---|---|
| 1 | Core State Engine | Done |
| 2 | Radiation Fault Injection (SEU, latch-up, telemetry) | Done |
| 2.5 | Extended Physics (13D obs, battery correction) | Done |
| 3 | 7-Action Control System | Done |
| 4 | RL Interface + Dataset Generation | Done |
| 4.3 | Robust 41D Dataset + Incremental Saving | Done |
| 5 | Multi-Objective Reward v2 | Done |
| 5.x | PPO Training + Benchmarking + YAML Configs | Done |
| 6 | RL Experiment Pipeline + Developer Dashboard | Done |
| 7 | Causal-Constrained RL | Next |

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the complete technical reference.
# STRATOS--final
