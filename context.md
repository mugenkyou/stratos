# STRATOS — Project Context

## What this is
Satellite fault recovery simulator. Software ONLY — no hardware, no orbital mechanics.

## What I'm building RIGHT NOW
The simulation environment only. NOT the RL agent, NOT the causal graph yet.

## Subsystems to model
- Power (battery_level, power_draw, solar_input)
- Thermal (temperature, cooling_efficiency)
- Processing (cpu_load, memory_integrity)
- Communication (signal_stability, health_score)

## Key constraint
Each subsystem state at t+1 = f(state_t, causal_inputs, radiation_event, recovery_action)

## Fault types to inject
SEU, Latch-up, Telemetry Corruption, Thermal Runaway, Power Distribution Fault

## Tech stack
Python, NumPy, SciPy, OpenAI Gym interface, Stable-Baselines3 compatible

## What I do NOT want
No RL training code yet. No causal discovery yet. Just the environment.