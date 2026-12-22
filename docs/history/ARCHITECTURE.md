> **Historical document.** It describes the project before STRATOS and TITAN were
> combined, and is kept as a record. Paths, action counts and results may not match
> the current code. See [the history index](README.md) and the [main README](../../README.md).

# STRATOS — Architecture and Usage Guide

A discrete-time satellite subsystem simulator built for reinforcement learning research. This document explains the full project structure, what each file does, and how to run experiments.

---

## Repository Structure

```
stratos-environment/
│
├── stratos/                        ← Core simulation library
│   ├── environment/                ← Simulation engine (Phases 1–4)
│   │   ├── state_model.py          ← Subsystem state + causal transition physics
│   │   ├── fault_injection.py      ← Radiation fault injection (5 fault types, state-dependent)
│   │   ├── actions.py              ← 7 discrete recovery actions + ACTION_COSTS table
│   │   ├── stratos_env.py          ← Core simulation loop (reset / step / run)
│   │   └── gym_env.py              ← Gymnasium wrapper (reward_version v1/v2)
│   │
│   ├── rewards/                    ← Pluggable reward modules
│   │   ├── reward_v1.py            ← Baseline: survival + action cost + failure penalty
│   │   └── reward_v2.py            ← Research-grade: 5-component multi-objective reward
│   │
│   ├── research/                   ← Research tooling and metrics
│   │   ├── dataset/                ← Trajectory logging and dataset export
│   │   │   ├── trajectory_logger.py    ← Per-step logger + multi-episode DatasetBuilder
│   │   │   ├── experiment_metadata.py  ← Experiment config capture → JSON
│   │   │   └── __init__.py
│   │   │
│   │   ├── experiments/            ← Structured experiment execution
│   │   │   ├── experiment_runner.py    ← ExperimentRunner + EvaluationSummary + metrics
│   │   │   └── __init__.py
│   │   │
│   │   └── policies/               ← Baseline reference policies
│   │       ├── baselines.py            ← no_action, random, heuristic
│   │       └── __init__.py
│   │
│   └── ui/                         ← Research dashboard
│       └── control_panel.py        ← 6-page Streamlit control panel (sidebar nav)
│
├── training/                       ← RL training and evaluation scripts
│   ├── train_ppo.py                ← PPO training (CLI + YAML, reward_version, storm profile)
│   ├── evaluate_model.py           ← Single-model evaluation
│   ├── evaluate_rl_policy.py       ← PPO vs 4 baselines benchmark
│   └── configs/
│       ├── ppo_low.yaml
│       ├── ppo_medium.yaml
│       └── ppo_high.yaml
│
├── tests/                          ← 394 tests across all phases (gitignored)
│   ├── test_phase1.py              ← Core physics, stability, failure triggers
│   ├── test_phase2.py              ← Fault injection, reproducibility, intensity profiles
│   ├── test_phase3.py              ← Action mechanics, trade-offs
│   ├── test_phase4.py              ← Gym interface, SB3 compatibility, dataset
│   ├── test_phase5.py              ← ExperimentRunner, baselines, metrics
│   ├── test_phase7_action_costs.py ← ACTION_COSTS, reward architecture (v1)
│   ├── test_phase8_physics_corrections.py ← Physics semantics, load_shedding, thermal
│   ├── test_phase9_reward_architecture.py ← reward_v1 components, gym integration
│   ├── test_phase10_fault_injection.py    ← 5 fault types, state-dependent probabilities
│   └── test_phase11_reward_v2.py         ← reward_v2 components, range, v1/v2 switching
│
├── runs/                           ← Experiment outputs  [gitignored]
│   ├── models/                     ← Saved PPO .zip files
│   └── <experiment_name>/
│       └── <timestamp>/
│           └── <policy_name>/
│               ├── dataset.csv     ← 41-column trajectory (s, a, r, s')
│               ├── metadata.json   ← Env + Policy config
│               └── summary.json    ← Computed metrics
│
├── .streamlit/config.toml          ← Dark theme configuration
├── README.md
├── ARCHITECTURE.md                 ← This file
└── .gitignore
```

---

## Observation Space (Gym)

`StratosGymEnv` returns `Box(shape=(13,), float32)` — all values normalised to `[0, 1]`:

| Index | Variable | Description |
|---|---|---|
| 0 | `battery_soc` | State of charge |
| 1 | `cpu_temperature` | CPU thermal state |
| 2 | `power_temperature` | Power unit thermal state |
| 3 | `cpu_load` | Processing load |
| 4 | `current_draw` | Power consumption |
| 5 | `memory_integrity` | Memory health |
| 6 | `signal_stability` | Comms link quality |
| 7 | `seu_flag` | Active SEU fault (0/1) |
| 8 | `latchup_flag` | Active latch-up fault (0/1) |
| 9 | `thermal_fault_flag` | Thermal runaway flag (0/1) |
| 10 | `memory_fault_flag` | Memory fault flag (0/1) |
| 11 | `power_fault_flag` | Power distribution fault flag (0/1) |
| 12 | `radiation_intensity` | Profile intensity (static per episode) |

---

## Dataset Schema (41 Columns)

The `TrajectoryLogger` exports a flat CSV/Parquet with 41 columns. Rows represent full RL transitions: $(s_t, a_t, r_t, s_{t+1}, \text{info})$.

| Category | Columns | Description |
|---|---|---|
| **Identifiers** | `episode_id`, `step` | Step 1 starts at t=0 |
| **State** ($s_t$) | `obs_voltage` ... `obs_recent_fault_count` | 13 observation variables at time $t$ |
| **Next State** ($s_{t+1}$) | `next_obs_voltage` ... `next_obs_recent_fault_count` | 13 observation variables at time $t+1$ |
| **True State** | `true_battery`, `true_temperature`, `true_cpu`, `true_comms` | Unperturbed ground truth |
| **Faults** | `fault_type` | Name of fault event at time $t$ |
| **Action** | `action`, `action_name`, `policy_name` | Action ID, label, and generating policy |
| **RL Metrics** | `reward`, `episode_return`, `episode_length` | Current reward, cumulative reward, total steps |
| **Termination** | `terminated`, `truncated` | Episode end flags |

> [!NOTE]
> **Incremental Saving:** Datasets are appended to disk after *every episode* to prevent data loss.
> **Isolation:** Every run is stored in a unique directory: `runs/<exp>/<YYYY_MM_DD_HH_MM_SS>/<policy>/`.

---

## Fault Injection System

Five fault types with state-dependent probabilities:

| Fault | Trigger | Effect |
|---|---|---|
| SEU | Radiation × SEU susceptibility | `memory_integrity -= eta` |
| LATCH_UP | Radiation × power temperature | `current_draw += gamma` |
| THERMAL_RUNAWAY | SEU history × cpu_temperature | `cpu_temperature += runaway_rate` |
| MEMORY_FAULT | Memory integrity degradation | `memory_integrity -= delta` |
| POWER_FAULT | Power temperature × base rate | `battery_soc -= alpha` |

Probabilities = `max(state_dependent_prob, legacy_static_prob)` — backward compatible with old tests.

---

## Reward System

Two reward versions, selectable at env construction:

### reward_v1 (baseline)
```
R = +1.0 (survival) - action_cost - 50.0 (on failure)
```

### reward_v2 (research-grade, default)
```
R = w1·uptime - w2·fault_severity - w3·energy_usage
      - w4·recovery_latency - w5·action_cost  [- 50 on failure]

w1=1.0, w2=2.0, w3=0.3, w4=1.5, w5=0.1
Range: [-3.5, +1] per step, -50 on terminal failure
```

---

## Step Cycle

```
1. FaultInjector.sample(state)     ← state-dependent radiation faults
2. ActionProcessor.apply(action)   ← recovery action modifies state
3. SubsystemPhysics.step()         ← causal transition equations
4. check_failure()                 ← episode ends if threshold breached
5. _get_observation()              ← noisy telemetry → 13D obs vector
6. compute_reward()                ← reward_v1 or reward_v2
```

---

## Evaluation Metrics

`ExperimentRunner.run()` computes:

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

## Radiation Profiles

| Profile | SEU prob | Latch-up prob | Typical survival |
|---|---|---|---|
| `low` | 0.02 | 0.01 | ~200 steps |
| `medium` | 0.06 | 0.03 | ~120 steps |
| `high` | 0.12 | 0.06 | ~51 steps |
| `storm` | 0.30+ | 0.15+ | ~20 steps |

---

## Training

```bash
# CLI
python training/train_ppo.py --profile medium --reward-version v2 --timesteps 200000 --seed 42

# YAML config
python training/train_ppo.py configs/ppo_medium.yaml

# Benchmark trained agent vs baselines
python training/evaluate_rl_policy.py \
    --model-path runs/models/ppo_medium_v2_seed42 \
    --radiation-profile high \
    --reward-version v2 \
    --episodes 50
```

---

## Developer Control Panel

```bash
streamlit run stratos/ui/control_panel.py
```

Six pages via sidebar navigation:
1. **Experiment Launcher** — train + evaluate with all options
2. **Policy Comparison** — run/load baseline comparisons + bar charts
3. **Training Visualization** — reward and survival curves from dataset CSV
4. **Action Distribution** — action histogram + multi-policy comparison
5. **Experiment History** — scan `runs/` for all completed summaries
6. **Dataset Viewer** — preview CSV + column stats + metadata

---

## Running Tests

```bash
python -m pytest tests/ -q
# 394 passed in ~8s
```

---

## Roadmap

| Phase | Description | Status |
|---|---|---|
| 1 | Core State Engine (4 subsystems) | Done |
| 2 | Radiation Fault Injection (SEU, latch-up, telemetry) | Done |
| 2.5 | Extended Physics (13D obs, SOC correction, clamping) | Done |
| 3 | 7-Action Control System | Done |
| 4 | RL Interface + Dataset Generation | Done |
| 4.2 | Experiment Runner + Baselines | Done |
| 4.3 | Fault Injection System Expansion (5 fault types) | Done |
| 5 | Structured Reward v2 (multi-objective) | Done |
| 5.1 | PPO Training Harness | Done |
| 5.2 | RL Policy Benchmarking | Done |
| 6 | RL Experiment Pipeline + Developer Dashboard | Done |
| 7 | Causal-Constrained RL | Next |
