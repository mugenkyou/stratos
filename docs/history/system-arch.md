> **Historical document.** It describes the project before STRATOS and TITAN were
> combined, and is kept as a record. Paths, action counts and results may not match
> the current code. See [the history index](README.md) and the [main README](../../README.md).

# STRATOS System Architecture

## 1. System Vision

STRATOS is a structured simulation and autonomous decision framework designed to evaluate radiation-induced fault recovery in satellite subsystems. The system combines a physics-accurate subsystem model with reinforcement learning to benchmark recovery performance across multiple policy types.

The architecture is modular by design. Each component is independently testable and replaceable.

---

## 2. High-Level Architecture

```
Physics Simulation          stratos/environment/state_model.py
        |
Radiation Fault Model       stratos/environment/fault_injection.py
        |
Recovery Action Layer       stratos/environment/actions.py
        |
Core Simulation Loop        stratos/environment/stratos_env.py
        |
Gym RL Interface            stratos/environment/gym_env.py     (reward_v1 | reward_v2)
        |
Reward Modules              stratos/rewards/reward_v1.py  |  stratos/rewards/reward_v2.py
        |
Dataset Generator           stratos/research/dataset/trajectory_logger.py
        |
Experiment Runner           stratos/research/experiments/experiment_runner.py
        |
Baseline Policies           stratos/research/policies/baselines.py
        |
RL Training Harness         training/train_ppo.py
        |
RL Evaluation               training/evaluate_rl_policy.py
        |
Developer Dashboard         stratos/ui/control_panel.py
```

---

## 3. Simulation Environment Layer

The Simulation Environment Layer models satellite subsystem behaviour as a discrete-time dynamical system.

**Subsystems modelled:**
- Power subsystem (battery_soc, current_draw, solar_charge)
- Thermal subsystem (cpu_temperature, power_temperature)
- Processing subsystem (cpu_load, memory_integrity)
- Communication subsystem (signal_stability)

**Observation space:** Box(shape=(13,), float32) — all values normalised to [0, 1].
13 dimensions: 7 continuous state variables + 5 binary fault flags + radiation_intensity.

**Step cycle:**
1. FaultInjector.sample(state) — state-dependent radiation faults
2. ActionProcessor.apply(action) — recovery action modifies state
3. SubsystemPhysics.step() — causal transition equations
4. check_failure() — episode ends if threshold breached
5. _get_observation() — noisy telemetry → 13D observation vector
6. compute_reward() — reward_v1 or reward_v2

---

## 4. Fault Injection Layer

Five fault types with state-dependent stochastic probabilities:

| Fault | Effect |
|---|---|
| SEU (Single Event Upset) | memory_integrity degradation |
| LATCH_UP | current_draw spike |
| THERMAL_RUNAWAY | escalating cpu_temperature |
| MEMORY_FAULT | memory_integrity degradation |
| POWER_FAULT | battery_soc drain |

Probabilities scale with radiation intensity, cpu_temperature, power_temperature, and fault history. Each fault type sets a binary flag in the observation vector to inform the agent.

---

## 5. Decision Layer (Agent Layer)

**Action space:** Discrete(7)

| Action | Purpose |
|---|---|
| NO_ACTION | Nominal operation |
| SUBSYSTEM_RESET | Clear fault state |
| MEMORY_SCRUB | Repair memory integrity |
| LOAD_SHEDDING | Reduce cpu_load and current_draw |
| POWER_CYCLE | Clear latch-up and power faults |
| THERMAL_THROTTLING | Reduce cpu_temperature |
| ISOLATE_SUBSYSTEM | Emergency isolation |

**Policies supported:**
- Rule-based heuristic (threshold-driven)
- Random baseline
- No-action baseline
- PPO (Proximal Policy Optimisation via Stable-Baselines3)

---

## 6. Reward Layer

Two reward functions, selectable at environment construction via `reward_version='v1'` or `'v2'`:

**reward_v1 (baseline):**
```
R = +1.0 (survival) - action_cost - 50.0 (on failure)
```

**reward_v2 (research-grade, default):**
```
R = 1.0·uptime - 2.0·fault_severity - 0.3·energy_usage
      - 1.5·recovery_latency - 0.1·action_cost  [- 50 on failure]
Range: [-3.5, +1] per step
```

---

## 7. Evaluation and Metrics Layer

The ExperimentRunner collects multi-episode trajectories and computes:

| Metric | Description |
|---|---|
| mean_survival | Average steps per episode |
| failure_rate | Fraction of episodes ending in failure |
| avg_total_reward | Mean total reward per episode |
| fault_recovery_rate | Fraction of fault steps followed by a clean step |
| energy_usage | Mean current_draw across all steps |
| action_distribution | Fraction of steps per action |

Results are persisted securely into timestamped directories (`runs/<experiment_name>/<timestamp>/<policy>/`) to prevent data loss. 

The generated `dataset.csv` contains a robust 41-column schema representing the full RL Markov transition $(s_t, a_t, r_t, s_{t+1}, \text{info})$. For documentation on hooking custom algorithms into this pipeline, see [CUSTOM_AGENTS.md](./CUSTOM_AGENTS.md).

---

## 8. Developer Dashboard

A Streamlit-based 6-page research control panel accessible at `http://localhost:8501`:

| Page | Purpose |
|---|---|
| Experiment Launcher | Train PPO + evaluate models |
| Policy Comparison | Run and compare baselines |
| Fault Analysis | Analyze cascading faults and recovery rates |
| Training Visualization | Reward and survival curves |
| Action Distribution | Action usage histograms |
| Experiment History | Browse all runs/ summaries |
| Dataset Viewer | Preview CSV + metadata |

Run with:
```bash
streamlit run stratos/ui/control_panel.py
```

---

## 9. Data Flow

```
1. Simulation updates subsystem state
2. Fault injection may modify state (state-dependent probability)
3. Observed telemetry is generated (13D obs vector, with noise)
4. Agent selects recovery action (0–6)
5. Action is applied to environment
6. Reward is computed (reward_v1 or reward_v2)
7. Step is logged to TrajectoryLogger
```

---

## 10. Design Principles

- **Modularity**: Each component independently testable and replaceable
- **Reproducibility**: Fixed seeds produce identical trajectories
- **Backward compatibility**: reward_v1 always available for baselines
- **Research focus**: Measurable improvement over rule-based baselines
- **Scope control**: Physics never changed outside a versioned phase

---

## 11. Project Status

| Phase | Description | Status |
|---|---|---|
| 1 | Core State Engine | Done |
| 2 | Radiation Fault Injection | Done |
| 2.5 | Extended Physics (13D obs) | Done |
| 3 | 7-Action Control System | Done |
| 4 | RL Interface + Dataset Pipeline | Done |
| 4.3 | Robust 41D Dataset + Incremental Saving | Done |
| 5 | Multi-Objective Reward v2 | Done |
| 5.x | PPO Training + Benchmarking | Done |
| 6 | RL Experiment Pipeline + Dashboard | Done |
| 7 | Causal-Constrained RL | Next |
