# Causal modelling

```bash
python training/train_pure_causal.py configs/causal_curriculum.yaml --track telemetry
stratos compare causal_sensor:models/causal_v2/telemetry.json
```

Training collects telemetry, learns a graph with the PC algorithm, fits linear equations and ranks the
actions by predicted effect.

- `causal_sensor` works from telemetry. It estimates the fault flags from the sensors.
- `causal` reads the true flags and is on the privileged track.

The policy file records whether its graph was learned or is the hand-written fallback.

**Limits.** In the graphs learned so far the fault flags have no parents, so the ranking depends mostly on
a hand-written table of action effects. Do not read these graphs as evidence about causes.
