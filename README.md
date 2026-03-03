# STRATOS — Satellite Fault Recovery Simulator

> **License: Proprietary — All Rights Reserved.**
> This software may not be used, copied, modified, or distributed without explicit written permission from the author. See [LICENSE](./LICENSE) for full terms.

A structured simulation framework for studying radiation-induced fault recovery in satellite subsystems. Designed to generate synthetic datasets for reinforcement learning research.

> **Current status: Phase 2 — Radiation Fault Injection Layer**
> Deterministic core engine + stochastic, seed-controlled fault injection. No RL, no actions.

---

## Project Structure

```
stratos-environment/
├── stratos/
│   ├── environment/
│   │   ├── state_model.py     # Subsystem state + causal transition equations
│   │   └── stratos_env.py     # Environment runner (reset / step / run)
│   └── logs/                  # Episode logs (future use)
├── tests/
│   └── test_phase1.py         # Pytest test suite
├── context.md                 # Project context and scope notes
└── system-arch.md             # Full system architecture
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
- `numpy`
- `pytest` (for tests only)

```bash
pip install numpy pytest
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

### Step-by-step control

```python
obs = env.reset()
for _ in range(500):
    obs, done, info = env.step()
    if info['fault_type']:
        print(f"Step {info['step']}: {info['fault_type']} on {info['fault_subsystem']}")
    if done:
        break
```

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

**41 tests** (16 Phase 1 + 25 Phase 2) covering:
- Long-run stability, causal degradation, failure triggering
- Reproducibility under fixed seed
- SEU, Latch-up, Telemetry Corruption fault effects
- Intensity profile ordering (high terminates before low)
- Full Phase 1 backward compatibility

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
| 2 | Fault Injection (SEU, Latch-up, Telemetry Corruption) | ✅ Done |
| 3 | Noisy Telemetry & Sensor Corruption | 🔜 |
| 4 | RL Agent Interface (`gym.Env` wrapper) | 🔜 |
| 5 | Causal-Constrained RL & Evaluation | 🔜 |
