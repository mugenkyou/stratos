# STRATOS — Satellite Fault Recovery Simulator

> **License: Proprietary — All Rights Reserved.**
> This software may not be used, copied, modified, or distributed without explicit written permission from the author. See [LICENSE](./LICENSE) for full terms.

A structured simulation framework for studying radiation-induced fault recovery in satellite subsystems. Designed to generate synthetic datasets for reinforcement learning research.

> **Current status: Phase 4.3 — Streamlit Control Panel**
> Gymnasium env + SB3 + dataset logging + baseline experiments + developer control panel.

---

## Project Structure

```
stratos-environment/
├── stratos/
│   ├── environment/        # Simulation engine (Phases 1–4)
│   │   ├── state_model.py  fault_injection.py  actions.py
│   │   ├── stratos_env.py  gym_env.py
│   ├── dataset/            # Trajectory logging + dataset export
│   │   ├── trajectory_logger.py  experiment_metadata.py
│   ├── experiments/        # Experiment runner + metrics
│   │   └── experiment_runner.py
│   ├── policies/           # Baseline reference policies
│   │   └── baselines.py
│   └── panel/              # Developer control panel
│       └── control_panel.py
├── training/               # CLI training + evaluation scripts
│   ├── train_ppo.py
│   └── evaluate_model.py
├── tests/                  # 176 tests across all phases
└── README.md  ARCHITECTURE.md  .gitignore
```

---

## Subsystems & Causal Chain

Each timestep, state evolves through a deterministic causal chain:

```
Battery drains
    └─► Temperature rises (less power regulation)
            └─► CPU health degrades (thermal stress)
                    └─► Communication health degrades (CPU instability)
```

| Variable | Range | Initial |
|---|---|---|
| `battery_level` | [0, 1] | 1.00 |
| `temperature` | [0, 1] | 0.20 |
| `cpu_health` | [0, 1] | 1.00 |
| `communication_health` | [0, 1] | 1.00 |

---

## Requirements

- Python 3.10+
- `numpy`, `pandas`
- `gymnasium`, `stable-baselines3`
- `streamlit` (control panel)
- `pyarrow` (optional, Parquet export)
- `pytest` (tests only)

```bash
pip install numpy pandas gymnasium stable-baselines3 streamlit pyarrow pytest
```

---

## Running the Simulation

### Phase 1 — Deterministic baseline (no faults)

```python
from stratos.environment import StratosEnv

env = StratosEnv()
history = env.run(max_steps=1000)
print(f"Steps: {len(history) - 1}")
print(f"Ended: {history[-1]['failure_reason']}")
```

### Phase 2 — With fault injection

```python
from stratos.environment import StratosEnv, FaultInjector, INTENSITY_PROFILES

# Use a preset intensity profile with a fixed seed for reproducibility
env = StratosEnv(fault_injector=FaultInjector(INTENSITY_PROFILES["medium"]))
history = env.run(max_steps=1000)

print(f"Steps: {len(history) - 1}")
print(f"Faults logged: {len(env.fault_log)}")
print(f"Ended: {history[-1]['failure_reason']}")
```

### Phase 4 — Gymnasium / SB3 RL training

```python
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES

env = StratosGymEnv(fault_injector=FaultInjector(INTENSITY_PROFILES["medium"]))
check_env(env)                                      # SB3 compliance check
model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=50_000)
```

### Phase 4.2 — Run baseline experiments

```python
from stratos.experiments import ExperimentRunner
from stratos.policies import no_action_policy, heuristic_policy, make_random_policy

runner = ExperimentRunner(env, base_dir="runs", fmt="csv")
results = runner.run_comparison(
    experiment_name="baseline_comparison",
    policies={"no_action": no_action_policy, "heuristic": heuristic_policy,
              "random": make_random_policy(seed=42)},
    n_episodes=30, seed=42,
)
for name, s in results.items():
    print(f"{name}: mean_survival={s.mean_survival:.1f}  failure_rate={s.failure_rate:.1%}")
```

### Phase 4.3 — Control panel (Streamlit)

```bash
streamlit run stratos/developer_control/control_panel.py
```

Opens at **http://localhost:8501** with sections for:
- 🧠 PPO training (profile / timesteps / seed / auto-named model save)
- 📊 Model evaluation (load saved `.zip`, run N episodes)
- 🔬 Baseline experiment comparison (no_action / random / heuristic)
- 💾 Dataset generation (policy selector, episodes, auto-save to `stratos/logs/`)

### Phase 4.3 — Train via CLI

```bash
python training/train_ppo.py --profile medium --timesteps 100000 --seed 42
# Saves to: runs/models/ppo_medium_seed42.zip

python training/evaluate_model.py --model-path runs/models/ppo_medium_seed42 --episodes 20
```

---

## Discrete Actions

| Action | Battery | Temp | CPU | Comms | Best use |
|---|---|---|---|---|---|
| `DO_NOTHING` | — | — | — | — | No-op |
| `REDUCE_LOAD` | −0.005 | −0.08 | +0.04 | — | Temp creeping up |
| `RESET_CPU` | −0.015 | — | +0.20 | −0.10 | CPU critical, comms healthy |
| `COOLING_MODE` | −0.010 | −0.12 | — | — | High temp, battery healthy |

### Custom radiation profile

```python
from stratos.environment import FaultInjector, RadiationProfile

profile = RadiationProfile(
    p_seu=0.08,
    p_latchup=0.03,
    p_telemetry=0.10,
    seed=42,        # fixed seed → reproducible
)
env = StratosEnv(fault_injector=FaultInjector(profile))
```

---

## Running Tests

```bash
python -m pytest tests/ -v
```

**176 tests** (16 Phase 1 + 25 Phase 2 + 30 Phase 3 + 41 Phase 4 + 28 Phase 4.1 + 36 Phase 4.2) covering:
- Gym API, obs/action spaces, reward, termination semantics
- Trajectory logger, DatasetBuilder, metadata JSON
- Experiment runner, baseline policies, metrics
- SB3 PPO `check_env`, training, predict
- Full backward compatibility across all phases

---

## Failure Conditions

The episode terminates when any threshold is breached:

| Condition | Default Threshold |
|---|---|
| `battery_level` < critical | 0.10 |
| `temperature` > max | 0.90 |
| `cpu_health` < min | 0.15 |
| `communication_health` < min | 0.10 |

---

## Radiation Intensity Profiles

| Profile | p_seu | p_latchup | p_telemetry | Episode length (seed=42) |
|---|---|---|---|---|
| `"low"` | 0.01 | 0.005 | 0.02 | ~200 steps |
| `"medium"` | 0.05 | 0.020 | 0.08 | ~120 steps |
| `"high"` | 0.12 | 0.060 | 0.18 | ~51 steps |
| baseline | — | — | — | 257 steps |

---

## Tuning Parameters

**Causal transition** — class constants in `StateTransition` (`state_model.py`):

```python
POWER_DRAW_RATE = 0.002        # battery drain per step
HEAT_GAIN = 0.030              # thermal rise as battery drops
COOLING_RATE = 0.005           # passive heat dissipation
THERMAL_STRESS_COEFFICIENT = 0.015   # CPU damage rate above safe temp
SAFE_TEMP_THRESHOLD = 0.55     # temp below which CPU is unaffected
COMM_DEGRADATION_COEFFICIENT = 0.020 # comms damage below cpu threshold
CPU_CRITICAL_THRESHOLD = 0.45  # cpu level below which comms degrade
```

**Fault injection** — fields on `RadiationProfile` (`fault_injection.py`).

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
| 4.3 | Streamlit Control Panel + CLI | ✅ Done |
| 5 | Causal-Constrained RL & Evaluation | 🔜 |
