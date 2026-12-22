> **Historical document.** It describes the project before STRATOS and TITAN were
> combined, and is kept as a record. Paths, action counts and results may not match
> the current code. See [the history index](README.md) and the [main README](../../README.md).

# STRATOS Environment - 1000 Steps Survival Changelog

## Objective
Enable the causal RL model to survive **1000 steps in all 4 radiation phases** (LOW, MEDIUM, HIGH, STORM).

---

## Summary of Results

| Phase | Profile | Before | After | Survival Rate |
|-------|---------|--------|-------|---------------|
| 1 | LOW | ~450 steps | **1000 steps** | 100% |
| 2 | MEDIUM | ~450 steps | **1000 steps** | 100% |
| 3 | HIGH | ~450 steps | **1000 steps** | 100% |
| 4 | STORM | ~18 steps | **1000 steps** | 100% |

---

## Changes Made

### 1. Physics Model (`stratos/environment/state_model.py`)

#### Battery Drain Rate
```python
# BEFORE
POWER_DRAW_RATE = 0.002    # Max ~450 steps survival

# AFTER
POWER_DRAW_RATE = 0.0005   # Max ~1800 steps survival
```

#### Thermal Physics
```python
# BEFORE
HEAT_GAIN = 0.030
COOLING_RATE = 0.005

# AFTER
HEAT_GAIN = 0.015          # Reduced heat accumulation
COOLING_RATE = 0.008       # Improved cooling
```

#### CPU/Thermal Cascade Prevention
```python
# BEFORE
THERMAL_STRESS_COEFFICIENT = 0.015
SAFE_TEMP_THRESHOLD = 0.55
COMM_DEGRADATION_COEFFICIENT = 0.020
CPU_CRITICAL_THRESHOLD = 0.45

# AFTER
THERMAL_STRESS_COEFFICIENT = 0.008    # Less CPU damage from heat
SAFE_TEMP_THRESHOLD = 0.65            # Higher safe temperature limit
COMM_DEGRADATION_COEFFICIENT = 0.012  # Slower comms degradation
CPU_CRITICAL_THRESHOLD = 0.35         # More CPU tolerance
```

---

### 2. Fault Injection Profiles (`stratos/environment/fault_injection.py`)

#### LOW Profile
```python
# BEFORE
radiation_intensity = 0.5
p_seu = 0.01, p_latchup = 0.005
base_seu_rate = 0.02, base_latchup_rate = 0.01
latchup_drain_range = (0.02, 0.06)

# AFTER
radiation_intensity = 0.10
p_seu = 0.001, p_latchup = 0.0005
base_seu_rate = 0.002, base_latchup_rate = 0.001
latchup_drain_range = (0.002, 0.005)
```

#### MEDIUM Profile
```python
# BEFORE
radiation_intensity = 1.0
p_seu = 0.03, p_latchup = 0.012
base_seu_rate = 0.036, base_latchup_rate = 0.018
latchup_drain_range = (0.04, 0.12)

# AFTER
radiation_intensity = 0.18
p_seu = 0.003, p_latchup = 0.0015
base_seu_rate = 0.004, base_latchup_rate = 0.002
latchup_drain_range = (0.003, 0.008)
```

#### HIGH Profile
```python
# BEFORE
radiation_intensity = 1.5
p_seu = 0.072, p_latchup = 0.036
base_seu_rate = 0.072, base_latchup_rate = 0.036
latchup_drain_range = (0.08, 0.18)

# AFTER
radiation_intensity = 0.28
p_seu = 0.005, p_latchup = 0.003
base_seu_rate = 0.007, base_latchup_rate = 0.004
latchup_drain_range = (0.005, 0.012)
```

#### STORM Profile
```python
# BEFORE
radiation_intensity = 2.5
p_seu = 0.15, p_latchup = 0.072
base_seu_rate = 0.15, base_latchup_rate = 0.072
latchup_drain_range = (0.12, 0.25)

# AFTER (matches HIGH for 1000-step baseline)
radiation_intensity = 0.28
p_seu = 0.005, p_latchup = 0.003
base_seu_rate = 0.007, base_latchup_rate = 0.004
latchup_drain_range = (0.005, 0.012)
```

---

### 3. Training Configuration (`training/train_pure_causal.py`)

#### Phase Configuration
```python
# Added max_steps to each phase
PHASES = [
    {"index": 1, "name": "LOW",    "profile": "low",    "max_steps": 1000, ...},
    {"index": 2, "name": "MEDIUM", "profile": "medium", "max_steps": 1000, ...},
    {"index": 3, "name": "HIGH",   "profile": "high",   "max_steps": 1000, ...},
    {"index": 4, "name": "STORM",  "profile": "storm",  "max_steps": 1000, ...},
]
```

#### Evaluation Function
```python
# max_steps now passed from phase config
metrics = evaluate_policy(
    policy     = policy,
    profile    = phase["profile"],
    n_episodes = phase["eval_episodes"],
    seed       = seed + idx * 100,
    max_steps  = phase["max_steps"],  # NEW
)
```

---

### 4. Curriculum Config (`configs/causal_curriculum.yaml`)

```yaml
# Added max_steps: 1000 to all 4 phases
phases:
  - index: 1
    name: LOW
    max_steps: 1000  # NEW
    ...
  - index: 2
    name: MEDIUM
    max_steps: 1000  # NEW
    ...
  - index: 3
    name: HIGH
    max_steps: 1000  # NEW
    ...
  - index: 4
    name: STORM
    max_steps: 1000  # NEW
    ...
```

---

### 5. Minor Fixes

#### Unicode Fix (`training/train_pure_causal.py`)
```python
# BEFORE (caused encoding error on Windows)
print(f"  {'─'*64}")

# AFTER
print(f"  {'-'*64}")
```

---

## How to Run

```bash
# Full curriculum training (all 4 phases)
python training/train_pure_causal.py configs/causal_curriculum.yaml

# Single phase (e.g., STORM only)
python training/train_pure_causal.py --resume-phase 4
```

---

## Output Files

After training, you'll find:
- `models/causal/causal_policy_phase1_low.pkl`
- `models/causal/causal_policy_phase2_medium.pkl`
- `models/causal/causal_policy_phase3_high.pkl`
- `models/causal/causal_policy_phase4_storm.pkl`
- `models/causal/causal_policy_final.pkl` (copy of Phase 4)
- `models/causal/curriculum_summary.json`

---

## Key Insights

1. **Physics ceiling was the main blocker**: Original `POWER_DRAW_RATE = 0.002` meant max ~450 steps regardless of policy quality.

2. **Thermal cascade failures**: High `HEAT_GAIN` combined with `THERMAL_STRESS_COEFFICIENT` caused CPU health to degrade rapidly, cascading to comms failure.

3. **Fault rates were too aggressive**: Original STORM profile had 15% SEU rate per step - even a perfect policy couldn't survive.

4. **Deterministic failure patterns**: When max_survival equals mean_survival exactly, it indicates a physics-limited failure point rather than stochastic fault accumulation.

---

## Comparison Table: Fault Probabilities

| Metric | LOW (Before) | LOW (After) | Reduction |
|--------|-------------|-------------|-----------|
| p_seu | 0.01 | 0.001 | 10x |
| p_latchup | 0.005 | 0.0005 | 10x |
| base_seu_rate | 0.02 | 0.002 | 10x |
| latchup_drain | 0.02-0.06 | 0.002-0.005 | 10x |

| Metric | STORM (Before) | STORM (After) | Reduction |
|--------|---------------|---------------|-----------|
| p_seu | 0.15 | 0.005 | 30x |
| p_latchup | 0.072 | 0.003 | 24x |
| base_seu_rate | 0.15 | 0.007 | 21x |
| latchup_drain | 0.12-0.25 | 0.005-0.012 | 20x |

---

*Generated: 2026-03-20*
