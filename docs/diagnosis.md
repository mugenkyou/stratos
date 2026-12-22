# Diagnosis

`diagnose` returns a report about the most severe active fault on the next step. It changes nothing on
the spacecraft but uses up the step and costs reward.

| Field | Meaning |
|---|---|
| `fault_probabilities` | probability of each class below |
| `top_fault` | the most likely class |
| `subsystem` | where the fault is |
| `temperature`, `trend` | computer temperature, and whether it is falling, steady or rising |
| `confidence` | highest probability before corruption |

{{ diagnosis_classes }}

## Noise

Each field is corrupted on its own with probability `diagnosis_noise`: 20% by default, 0 to 40% in the
benchmark. A corrupted field is replaced by a random value and nothing marks it. The truth and the
names of the corrupted fields go to the audit log. `diagnosis_accuracy` measures the reports apart
from recovery.

## What counts as active

`scenario.diagnosis_model` decides it:

- **`damage_v2`** (default): a fault whose damage is still out of range, by the same rules that score
  recovery, or whose flag is up.
- **`flags_v1`**: only a fault whose flag is up. Most flags last one step, so a report one step later
  says `none` while the damage remains. Runs made before this setting existed used this model, and so
  does the `radiation-grid-v1` suite.

Damage that a mission starts with has no fault event, so `damage_v2` does not report it.
