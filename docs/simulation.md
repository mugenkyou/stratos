# Simulation dynamics

All quantities are fractions between 0 and 1, and all rates are per step. A step has no fixed length
in seconds.

!!! warning "Not calibrated"
    Every coefficient was tuned by hand by the STRATOS and TITAN authors so that episodes are
    interesting. None comes from a datasheet or flight data.

## Telemetry variables

| Variable | Next value |
|---|---|
| `cpu_temperature` T | T + alpha_heat_gen x load - beta_cooling x max(cooling_headroom, 1 - T) + noise(0.01) |
| `current_draw` I | I x (1 + gamma_latchup) while latched up, otherwise I x (1 - delta_recovery); less half of any load shed |
| `battery_soc` | battery_soc - I x voltage + solar_charge |
| `memory_integrity` | minus eta_memory_damage after an upset, plus mu_memory_repair for a scrub |
| `cpu_load` L | L x (1 - load shed), then 5% of the way back to 0.30, plus noise |
| `voltage` | moves toward VOLTAGE_NOMINAL x (0.3 + 0.7 x battery_level), plus noise(0.01) |
| `power_temperature` | heated by current_draw and temperature, less a constant |

{{ physics }}

The two presets come from the two original projects. The preset is recorded with every run. A manifest
can replace single coefficients with `engine.physics`.

## Mission variables

Four variables have no sensor, and they decide whether the mission survives.

| Variable | Next value |
|---|---|
| `battery_level` B | B - POWER_DRAW_RATE, less the cost of the action |
| `temperature` | + HEAT_GAIN x (1 - B) - COOLING_RATE |
| `cpu_health` | falls when temperature is above SAFE_TEMP_THRESHOLD |
| `communication_health` | falls when cpu_health is below CPU_CRITICAL_THRESHOLD |

{{ mission_physics }}

Below a `battery_level` of about 0.47, heating is stronger than cooling and `temperature` starts to
climb. A controller that acts often reaches this point without any warning in its telemetry.

## Limits

{{ limits }}
