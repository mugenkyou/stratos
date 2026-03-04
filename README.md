# STRATOS — Satellite Fault Recovery Simulator

> **License: Proprietary — All Rights Reserved.**
> This software may not be used, copied, modified, or distributed without explicit written permission from the author. See [LICENSE](./LICENSE) for full terms.

A structured simulation framework for studying radiation-induced fault recovery in satellite subsystems. Designed to generate synthetic datasets for reinforcement learning research.

> **Current status: Phase 4 — RL Interface and Dataset Generation**
> Gymnasium-compatible env + SB3-ready + trajectory dataset logging. No RL policies included.

---

## Project Structure

```
stratos-environment/
├── stratos/
│   ├── environment/
│   │   ├── state_model.py      # Subsystem state + causal transition
│   │   ├── fault_injection.py  # Radiation fault injection (Phase 2)
│   │   ├── actions.py          # Discrete action space (Phase 3)
│   │   ├── stratos_env.py      # Core environment runner
│   │   └── gym_env.py          # Gymnasium wrapper (Phase 4)
│   └── dataset/
│       └── trajectory_logger.py # TrajectoryLogger + DatasetBuilder
├── tests/
│   ├── test_phase1.py
│   ├── test_phase2.py
│   ├── test_phase3.py
│   └── test_phase4.py
└── README.md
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
- `gymnasium`, `stable-baselines3` (Phase 4 gym interface)
- `pyarrow` (optional, for Parquet export)
- `pytest` (tests only)

```bash
pip install numpy pandas gymnasium stable-baselines3 pyarrow pytest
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

### Phase 4 — Dataset generation

```python
from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES
from stratos.dataset import DatasetBuilder

env = StratosGymEnv(fault_injector=FaultInjector(INTENSITY_PROFILES["high"]))
builder = DatasetBuilder(env)
df = builder.collect(n_episodes=100, seed=42)
df.to_csv("stratos/logs/dataset.csv", index=False)
print(df.shape, df.columns.tolist())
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

**112 tests** (16 + 25 + 30 + 41 Phase 4) covering:
- Gym API compliance, obs/action spaces, reward design
- Terminated vs truncated semantics
- Trajectory logger and DatasetBuilder columns/export
- SB3 PPO `check_env`, instantiation, short training, predict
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
| 5 | Causal-Constrained RL & Evaluation | 🔜 |
