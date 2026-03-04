# STRATOS — Satellite Fault Recovery Simulator

> **License: Proprietary — All Rights Reserved.**
> This software may not be used, copied, modified, or distributed without explicit written permission from the author. See [LICENSE](./LICENSE) for full terms.

A structured simulation framework for studying radiation-induced fault recovery in satellite subsystems. STRATOS provides a complete pipeline from physics simulation through reinforcement learning training, baseline benchmarking, and reproducible experiment management.

> **Current status: Phase 5.3 — Complete**
> Environment + RL + dataset pipeline + benchmarking + experiment runner + reproducibility + developer UI.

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
Dataset Generator           stratos/dataset/trajectory_logger.py
        |
Experiment Runner           stratos/experiments/experiment_runner.py
        |
Baseline Benchmarking       stratos/policies/baselines.py
        |
RL Training Harness         training/train_ppo.py
        |
Reproducible Configs        training/configs/ppo_{low,medium,high}.yaml
        |
Developer Control Panel     stratos/developer_control/control_panel.py
```

---

## Project Structure

```
stratos-environment/
|
+-- stratos/
|   +-- environment/            Physics + RL interface
|   |   +-- state_model.py      Subsystem state + causal transitions
|   |   +-- fault_injection.py  Radiation fault injection (SEU, latch-up, telemetry)
|   |   +-- actions.py          Discrete recovery actions
|   |   +-- stratos_env.py      Core simulation loop
|   |   +-- gym_env.py          Gymnasium-compatible wrapper
|   |
|   +-- dataset/                Trajectory logging + export
|   |   +-- trajectory_logger.py   TrajectoryLogger + DatasetBuilder
|   |   +-- experiment_metadata.py Experiment config capture -> JSON
|   |
|   +-- experiments/            Structured experiment execution
|   |   +-- experiment_runner.py   ExperimentRunner + EvaluationSummary + metrics
|   |
|   +-- policies/               Baseline reference policies
|   |   +-- baselines.py        no_action, random, heuristic
|   |
|   +-- developer_control/      Developer launcher UI
|       +-- control_panel.py    Streamlit control panel
|
+-- training/                   RL training + evaluation scripts
|   +-- train_ppo.py            PPO training (CLI + YAML config)
|   +-- evaluate_model.py       Single-model evaluation
|   +-- evaluate_rl_policy.py   PPO vs baselines benchmark
|   +-- configs/
|       +-- ppo_low.yaml
|       +-- ppo_medium.yaml
|       +-- ppo_high.yaml
|
+-- tests/                      176 tests across all phases
+-- runs/                       Experiment outputs (gitignored)
+-- .streamlit/config.toml      Dark theme configuration
+-- README.md
+-- ARCHITECTURE.md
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

## Subsystems and Causal Chain

Each timestep evolves through a deterministic causal chain:

```
Battery drains
    -> Temperature rises
        -> CPU health degrades
            -> Communication health degrades
```

| Variable | Range | Failure threshold |
|---|---|---|
| `battery_level` | [0, 1] | < 0.10 |
| `temperature` | [0, 1] | > 0.90 |
| `cpu_health` | [0, 1] | < 0.15 |
| `communication_health` | [0, 1] | < 0.10 |

---

## Recovery Actions

| Action | Battery | Temp | CPU | Comms | Use when |
|---|---|---|---|---|---|
| `DO_NOTHING` | — | — | — | — | Nominal conditions |
| `REDUCE_LOAD` | -0.005 | -0.08 | +0.04 | — | Temperature rising |
| `RESET_CPU` | -0.015 | — | +0.20 | -0.10 | CPU critical |
| `COOLING_MODE` | -0.010 | -0.12 | — | — | High temperature |

---

## Radiation Profiles

| Profile | SEU prob | Latch-up prob | Typical survival |
|---|---|---|---|
| `low` | 0.02 | 0.01 | ~200 steps |
| `medium` | 0.06 | 0.03 | ~120 steps |
| `high` | 0.12 | 0.06 | ~51 steps |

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

env = StratosGymEnv(fault_injector=FaultInjector(INTENSITY_PROFILES["medium"]))
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(0)
```

### 3. Train a PPO agent

```bash
# Via YAML config (recommended — fully reproducible)
python training/train_ppo.py training/configs/ppo_medium.yaml

# Via CLI
python training/train_ppo.py --profile medium --timesteps 100000 --seed 42
# Saves to: runs/models/ppo_medium_seed42.zip
```

### 4. Evaluate and benchmark

```bash
# Single model evaluation
python training/evaluate_model.py \
    --model-path runs/models/ppo_medium_seed42 \
    --episodes 20 \
    --compare-baseline

# PPO vs all baselines
python training/evaluate_rl_policy.py \
    --model-path runs/models/ppo_medium_seed42 \
    --radiation-profile medium \
    --episodes 50 \
    --experiment-name rl_vs_baselines
```

### 5. Run baseline comparison

```python
from stratos.experiments import ExperimentRunner
from stratos.policies import no_action_policy, heuristic_policy, make_random_policy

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
    print(f"{name}: mean_survival={s.mean_survival:.1f}  failure_rate={s.failure_rate:.1%}")
```

### 6. Developer control panel

```bash
streamlit run stratos/developer_control/control_panel.py
```

Opens at http://localhost:8501 with sections for RL training, model evaluation, baseline experiments, and dataset generation.

---

## Experiment Configs (YAML)

```yaml
# training/configs/ppo_medium.yaml
experiment_name: ppo_medium
radiation_profile: medium
timesteps: 200000
seed: 42

ppo:
  learning_rate: 0.0003
  gamma: 0.99
  n_steps: 2048
  batch_size: 64
  ent_coef: 0.01
```

All fields are overridable via CLI. Model is saved as `runs/models/{experiment_name}_seed{seed}.zip`.

---

## Experiment Output Structure

```
runs/
+-- models/
|   +-- ppo_medium_seed42.zip
+-- rl_vs_baselines/
    +-- comparison.json
    +-- no_action/   dataset.csv  metadata.json  summary.json
    +-- random/      dataset.csv  metadata.json  summary.json
    +-- heuristic/   dataset.csv  metadata.json  summary.json
    +-- ppo_agent/   dataset.csv  metadata.json  summary.json
```

---

## Evaluation Metrics

| Metric | Description |
|---|---|
| `mean_survival` | Average steps per episode |
| `median_survival` | Median steps |
| `failure_rate` | Fraction of episodes ending in subsystem failure |
| `avg_total_reward` | Mean total reward per episode |
| `avg_step_reward` | Mean per-step reward |
| `action_distribution` | Fraction of steps per action type |

---

## PPO Hyperparameters

| Parameter | Value |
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
python -m pytest tests/ -v
```

176 tests across all phases (Phase 1-4.2), covering:
- Physics correctness and causal chain
- Fault injection and reproducibility
- Action mechanics and trade-offs
- Gym API compliance and SB3 compatibility
- Dataset export, metadata, and persistence
- Experiment runner and evaluation metrics
- Baseline policy behaviour

---

## Roadmap

| Phase | Description | Status |
|---|---|---|
| 1 | Core State Engine | Done |
| 2 | Radiation Fault Injection | Done |
| 3 | Action and Intervention System | Done |
| 4 | RL Interface + Dataset Generation | Done |
| 4.1 | Dataset Persistence and Metadata | Done |
| 4.2 | Experiment Runner and Baselines | Done |
| 4.3 | Developer Control Panel | Done |
| 5.1 | PPO Training Harness | Done |
| 5.2 | RL Policy Benchmarking | Done |
| 5.3 | YAML Configs + Dark Control Panel | Done |
| 6 | Causal-Constrained RL and Evaluation | Next |

---

## Tuning Reference

**Physics constants** (`stratos/environment/state_model.py`):

```python
POWER_DRAW_RATE = 0.002
HEAT_GAIN = 0.030
COOLING_RATE = 0.005
THERMAL_STRESS_COEFFICIENT = 0.015
SAFE_TEMP_THRESHOLD = 0.55
COMM_DEGRADATION_COEFFICIENT = 0.020
CPU_CRITICAL_THRESHOLD = 0.45
```

**Fault injection** — fields on `RadiationProfile` in `stratos/environment/fault_injection.py`.

See [ARCHITECTURE.md](./ARCHITECTURE.md) for the complete technical reference.
