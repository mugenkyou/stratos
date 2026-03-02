# STRATOS — Satellite Fault Recovery Simulator

> **License: Proprietary — All Rights Reserved.**
> This software may not be used, copied, modified, or distributed without explicit written permission from the author. See [LICENSE](./LICENSE) for full terms.

A structured simulation framework for studying radiation-induced fault recovery in satellite subsystems. Designed to generate synthetic datasets for reinforcement learning research.

> **Current status: Phase 1 — Core State Engine**
> No RL, no fault injection, no actions. Just the deterministic environment.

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
- `pytest` (for tests only)

```bash
pip install pytest
```

No other dependencies in Phase 1.

---

## Running the Simulation

```python
from stratos.environment import StratosEnv

env = StratosEnv()
history = env.run(max_steps=1000)

print(f"Steps: {len(history) - 1}")
print(f"Ended: {history[-1]['failure_reason']}")
```

### Step-by-step control

```python
env = StratosEnv()
obs = env.reset()

for _ in range(500):
    obs, done, info = env.step()
    if done:
        print(f"Failure at step {info['step']}: {info['failure_reason']}")
        break
```

### Custom initial conditions

```python
from stratos.environment import StratosEnv, SubsystemState, StateBounds

env = StratosEnv(
    initial_state=SubsystemState(
        battery_level=0.5,
        temperature=0.4,
        cpu_health=1.0,
        communication_health=1.0,
    ),
    bounds=StateBounds(
        battery_critical=0.10,
        temperature_max=0.90,
        cpu_min=0.15,
        comms_min=0.10,
    ),
    max_steps=2000,
)

history = env.run()
```

---

## Running Tests

```bash
python -m pytest tests/test_phase1.py -v
```

**16 tests** covering:
- Long-run stability (2000+ steps without crash)
- Causal degradation (battery → temperature → CPU → comms)
- Failure condition triggering (power, thermal, CPU, comms)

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

## Tuning Simulation Parameters

All coefficients are class-level constants in `StateTransition` (`state_model.py`):

```python
class StateTransition:
    POWER_DRAW_RATE = 0.002        # battery drain per step
    HEAT_GAIN = 0.030              # thermal rise rate as battery drops
    COOLING_RATE = 0.005           # passive heat dissipation per step
    THERMAL_STRESS_COEFFICIENT = 0.015   # CPU damage rate above safe temp
    SAFE_TEMP_THRESHOLD = 0.55     # temp below which CPU is safe
    COMM_DEGRADATION_COEFFICIENT = 0.020 # comms damage rate below cpu threshold
    CPU_CRITICAL_THRESHOLD = 0.45  # cpu below which comms degrade
```

---

## Roadmap

| Phase | Description | Status |
|---|---|---|
| 1 | Core State Engine | ✅ Done |
| 2 | Fault Injection (SEU, Latch-up, Thermal Runaway, etc.) | 🔜 |
| 3 | Noisy Telemetry & Sensor Corruption | 🔜 |
| 4 | RL Agent Interface (`gym.Env` wrapper) | 🔜 |
| 5 | Causal-Constrained RL & Evaluation | 🔜 |
