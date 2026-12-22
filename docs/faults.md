# Fault models

{{ fault_types }}

"Before" is the value just ahead of the fault. A fault is recovered when every rule holds for five
steps in a row. Chances are per step; `rate` and `intensity` come from the radiation profile.

Each fault has a severity from 1 to 3 that multiplies its size by 1, 1.5 or 2. Several faults can
happen in one step. A sixth type, `TELEMETRY_CORRUPTION`, only adds sensor noise and never changes
the spacecraft.

## Outcomes

| Outcome | Meaning |
|---|---|
| `recovered` | the damage was out of range and came back |
| `unrecovered` | still out of range when the episode ended |
| `absorbed` | never out of range, so there was nothing to recover; left out of the rate |
| `not_reached` | scheduled for after the spacecraft was lost; counts as not recovered |

## Radiation profiles

{{ profiles }}

`original_v1` and `rebalanced_v1` are older profile sets, kept so that old results can be repeated.

## Schedules

With `schedule: external` (the default) the faults are drawn from the seed before the episode, at the
rates of a fixed reference state. Every controller then meets the same faults. With
`state_dependent` they are drawn as the state evolves, so a controller's own actions change them and
runs are not paired.

To add a fault, see [First fault model](tutorials.md#first-fault-model).
