# STRATOS — Project Context

## What this is
Satellite fault recovery simulator. Software only — no hardware, no orbital mechanics.

## Current state (Phase 6 — Complete)
Full pipeline operational: physics simulation → fault injection → 7-action recovery system → 13D observation space → reward_v2 multi-objective reward → PPO training → experiment evaluation → developer dashboard.

## Subsystems modelled
- Power: battery_soc, current_draw, solar charge
- Thermal: cpu_temperature, power_temperature, thermal throttling
- Processing: cpu_load, memory_integrity
- Communication: signal_stability, telemetry noise
- Radiation flags: seu_flag, latchup_flag, thermal_fault_flag, memory_fault_flag, power_fault_flag

## MDP definition
- State space: R^13 (Box, float32, all normalised [0,1])
- Action space: Discrete(7) — NO_ACTION, SUBSYSTEM_RESET, MEMORY_SCRUB, LOAD_SHEDDING, POWER_CYCLE, THERMAL_THROTTLING, ISOLATE_SUBSYSTEM
- Reward: reward_v2 multi-objective (uptime, fault_severity, energy_usage, recovery_latency, action_cost)
- Gamma: 0.99

## Fault types
SEU, Latch-up, Thermal Runaway, Memory Fault, Power Distribution Fault
State-dependent fault probabilities driven by temperature, radiation intensity, and fault history.

## Tech stack
Python, NumPy, Pandas, Gymnasium, Stable-Baselines3, Streamlit

## Key constraint
Each subsystem state at t+1 = f(state_t, causal_inputs, radiation_event, recovery_action)
Physics lives in state_model.py — never modify observation or action space without a full phase.

## What is NOT in scope
No causal discovery yet. No hardware deployment yet. No multi-agent. No continuous action space.