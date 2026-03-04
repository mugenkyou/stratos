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
│   │   ├── fault_injection.py      ← Radiation fault injection (SEU, Latch-Up, Telemetry)
│   │   ├── actions.py              ← Discrete recovery action definitions
│   │   ├── stratos_env.py          ← Core simulation loop (reset / step / run)
│   │   └── gym_env.py              ← Gymnasium wrapper for RL training
│   │
│   ├── dataset/                    ← Trajectory logging and dataset export
│   │   ├── trajectory_logger.py    ← Per-step logger + multi-episode DatasetBuilder
│   │   ├── experiment_metadata.py  ← Experiment config capture → JSON
│   │   └── __init__.py
│   │
│   ├── experiments/                ← Structured experiment execution
│   │   ├── experiment_runner.py    ← ExperimentRunner + EvaluationSummary + metrics
│   │   └── __init__.py
│   │
│   └── policies/                   ← Baseline reference policies
│       ├── baselines.py            ← no_action, random, heuristic
│       └── __init__.py
│
├── tests/                          ← Full test suite (176 tests)
│   ├── test_phase1.py              ← Core physics, stability, failure triggers
│   ├── test_phase2.py              ← Fault injection, reproducibility, intensity
│   ├── test_phase3.py              ← Action mechanics, trade-offs, policy comparison
│   ├── test_phase4.py              ← Gym interface, SB3 compatibility
│   ├── test_phase4_1.py            ← Dataset persistence, metadata JSON
│   └── test_phase4_2.py            ← Experiment runner, baseline policies, metrics
│
├── runs/                           ← Experiment outputs  [gitignored]
│   └── <experiment_name>/
│       ├── dataset.csv
│       ├── metadata.json
│       └── summary.json
│
├── stratos/logs/                   ← Manual dataset exports  [gitignored]
├── README.md
├── ARCHITECTURE.md                 ← This file
├── requirements.txt
└── .gitignore
```

---

## How the Simulation Works

### State variables

The satellite has four health metrics, all normalised to `[0, 1]`:

| Variable | Description | Safe range |
|---|---|---|
| `battery_level` | Available power | > 0.10 |
| `temperature` | Core temperature | < 0.90 |
| `cpu_health` | CPU integrity | > 0.15 |
| `communication_health` | Comms link quality | > 0.10 |

### Step cycle (what happens every timestep)

```
1. FaultInjector.sample()       ← radiation perturbs true state   [Phase 2]
2. ActionProcessor.apply()      ← controller intervenes            [Phase 3]
3. StateTransition.step()       ← physics evolves causally         [Phase 1]
4. check_failure()              ← episode ends if any threshold hit
5. _get_observation()           ← noisy telemetry returned to agent
```

### Causal chain
Battery drains → temperature rises → CPU degrades → comms collapse.

### Episode termination
An episode ends when any variable breaches its threshold, or `max_steps` is reached (timeout).

### Actions

| # | Action | Battery | Temp | CPU | Comms | Use when |
|---|---|---|---|---|---|---|
| 0 | `DO_NOTHING` | — | — | — | — | Nominal conditions |
| 1 | `REDUCE_LOAD` | −0.005 | −0.08 | +0.04 | — | Temp creeping up |
| 2 | `RESET_CPU` | −0.015 | — | +0.20 | −0.10 | CPU critical |
| 3 | `COOLING_MODE` | −0.010 | −0.12 | — | — | High temp, battery healthy |

---

## Installation

```bash
git clone https://github.com/mugenkyou/stratos-environment
cd stratos-environment
pip install -r requirements.txt
```

**Requirements:** `numpy`, `pandas`, `gymnasium`, `stable-baselines3`, `pyarrow` (optional), `pytest`

---

## Quickstart — Run the Environment

### 1. Pure simulation (no RL, no faults)

```python
from stratos.environment import StratosEnv

env = StratosEnv(max_steps=2000)
history = env.run()

print(f"Survived: {env.step_count} steps")
print(f"Ended:    {history[-1]['failure_reason']}")
```

### 2. With radiation faults + heuristic policy

```python
from stratos.environment import StratosEnv, FaultInjector, INTENSITY_PROFILES, ActionType

env = StratosEnv(
    fault_injector=FaultInjector(INTENSITY_PROFILES["high"]),
    max_steps=2000
)

def policy(obs):
    if obs["temperature"] > 0.70:   return ActionType.COOLING_MODE
    elif obs["cpu_health"] < 0.50:  return ActionType.RESET_CPU
    elif obs["temperature"] > 0.55: return ActionType.REDUCE_LOAD
    return ActionType.DO_NOTHING

history = env.run(max_steps=2000, policy=policy)
print(f"Survived: {env.step_count} steps")
```

### 3. Gymnasium interface (for RL training)

```python
from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES

env = StratosGymEnv(
    fault_injector=FaultInjector(INTENSITY_PROFILES["medium"]),
    max_steps=1000
)

obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(0)  # 0 = DO_NOTHING
```

### 4. Train with Stable-Baselines3 PPO

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES

env = StratosGymEnv(fault_injector=FaultInjector(INTENSITY_PROFILES["medium"]))
check_env(env)                          # Validates Gym compliance

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=100_000)
```

---

## Running Experiments

### Single policy experiment

```python
from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES
from stratos.experiments import ExperimentRunner
from stratos.policies import heuristic_policy

env = StratosGymEnv(fault_injector=FaultInjector(INTENSITY_PROFILES["high"]))
runner = ExperimentRunner(env, base_dir="runs", fmt="csv")

summary = runner.run(
    experiment_name="heuristic_high_rad",
    policy=heuristic_policy,
    policy_name="heuristic",
    n_episodes=50,
    seed=42,
)
print(summary)
# → EvaluationSummary(policy='heuristic', episodes=50, mean_survival=102.0, failure_rate=100.00%)
```

Output saved to:
```
runs/heuristic_high_rad/
├── dataset.csv
├── metadata.json
└── summary.json
```

### Compare multiple policies side-by-side

```python
from stratos.policies import no_action_policy, make_random_policy, heuristic_policy

results = runner.run_comparison(
    experiment_name="baseline_comparison",
    policies={
        "no_action": no_action_policy,
        "random":    make_random_policy(seed=42),
        "heuristic": heuristic_policy,
    },
    n_episodes=30,
    seed=42,
)

for name, s in results.items():
    print(f"{name}: mean_survival={s.mean_survival:.1f}  failure_rate={s.failure_rate:.1%}")
```

Output:
```
runs/baseline_comparison/
├── comparison.json          ← all policies in one file
├── no_action/  dataset.csv  metadata.json  summary.json
├── random/     dataset.csv  metadata.json  summary.json
└── heuristic/  dataset.csv  metadata.json  summary.json
```

### Collect a dataset only (no experiment structure)

```python
from stratos.dataset import DatasetBuilder

builder = DatasetBuilder(env)
df = builder.collect(
    n_episodes=100,
    seed=42,
    save_path="stratos/logs",        # directory → auto-named file
    fmt="csv",
    policy_name="heuristic",
)
print(df.shape)   # (n_rows, 17)
```

---

## Radiation Profiles

Three presets control fault frequency and severity:

| Profile | SEU prob | Latch-Up prob | Telemetry noise | Typical survival |
|---|---|---|---|---|
| `"low"` | 0.02 | 0.01 | 0.05 | ~200 steps |
| `"medium"` | 0.06 | 0.03 | 0.10 | ~120 steps |
| `"high"` | 0.12 | 0.06 | 0.18 | ~51 steps |

```python
from stratos.environment import FaultInjector, INTENSITY_PROFILES

injector = FaultInjector(INTENSITY_PROFILES["medium"], )  # seed via RadiationProfile
```

---

## Evaluation Metrics

Every `ExperimentRunner.run()` computes:

| Metric | Description |
|---|---|
| `mean_survival` | Average steps per episode |
| `median_survival` | Median steps |
| `failure_rate` | Fraction of episodes ending in failure (not timeout) |
| `avg_total_reward` | Mean total reward per episode |
| `avg_step_reward` | Mean per-step reward |
| `action_distribution` | Fraction of steps per action |

---

## Running Tests

```bash
python -m pytest tests/ -v
```

**176 tests** — all phases covered, runs in ~6 seconds.

---

## Observation Space (Gym)

The `StratosGymEnv` returns a `Box(shape=(5,), float32)` observation:

| Index | Variable | Note |
|---|---|---|
| 0 | `battery_level` | From telemetry (may be noisy) |
| 1 | `temperature` | From telemetry |
| 2 | `cpu_health` | From telemetry |
| 3 | `communication_health` | From telemetry |
| 4 | `radiation_intensity` | Static per episode, derived from injector profile |

---

## Reward Function

```
reward = +1.0 (survival bonus)
       - action_cost
       - 50.0 (on failure only)
```

| Action | Cost |
|---|---|
| `DO_NOTHING` | 0.0 |
| `REDUCE_LOAD` | 0.5 |
| `COOLING_MODE` | 1.0 |
| `RESET_CPU` | 1.5 |

`terminated=True` → subsystem failure. `truncated=True` → timeout (`max_steps` reached).

---

## Roadmap

| Phase | Description | Status |
|---|---|---|
| 1 | Core State Engine | ✅ Done |
| 2 | Radiation Fault Injection | ✅ Done |
| 3 | Action & Intervention System | ✅ Done |
| 4 | RL Interface + Dataset Generation | ✅ Done |
| 4.1 | Dataset Persistence & Metadata | ✅ Done |
| 4.2 | Experiment Runner & Baselines | ✅ Done |
| 5 | Causal-Constrained RL & Evaluation | 🔜 |
