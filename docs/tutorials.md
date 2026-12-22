# Tutorials

Every example on this page runs in the test suite. The first notebook version is in
`notebooks/tutorial.ipynb` and works in Google Colab.

## First simulation

```python
import gymnasium as gym
import stratos    # registers the environments

env = gym.make("Stratos/FaultRecovery-v1", radiation="high", max_steps=200)
obs, info = env.reset(seed=7)
total = 0.0
for _ in range(200):
    obs, reward, terminated, truncated, info = env.step(0)    # 0 = no_action
    total += reward
    if terminated or truncated:
        break
print(info["failure_reason"], round(total, 1))
```

The same seed always gives the same episode.

## First custom controller

A controller returns an action for each observation. `self.read(obs)` gives the values by name, and
`info["diagnosis"]` holds the reply to a `diagnose` action on the step before.

```python
import stratos as st

@st.register_controller("careful_scrub")
class CarefulScrub(st.Controller):
    """Repairs memory when it drops, then waits for the repair to show."""

    def reset(self, seed=None):
        self.wait = 0

    def act(self, obs, info):
        self.wait = max(0, self.wait - 1)
        if self.read(obs)["memory_integrity"] < 0.9 and self.wait == 0:
            self.wait = 3
            return st.Action.MEMORY_SCRUB
        return st.Action.NO_ACTION

run = st.compare(["careful_scrub"], radiation="high", episodes=5, max_steps=300)
print(st.table(run))
```

To use it from the command line, put it in a file with the line
`STRATOS_CONTRACT = "obs_v1/action_v1"` and add `--plugin FILE`:

```bash
stratos compare threshold_scrub --plugin examples/my_controller.py --episodes 3 --max-steps 200
```

## First fault model

A fault says how likely it is, what it damages and when that damage counts as repaired.

```python
@st.register_fault("RADIO_DEGRADATION")
class RadioDegradation(st.Fault):
    """Illustration only: not a calibrated model."""

    subsystem = "communications"
    recovery = (("communication_health", +1, 1.0, 0.01),)    # back to its value before, or 1.0

    def probability(self, state, profile):
        return 0.01 * profile.radiation_intensity

    def apply(self, state, severity, rng):
        loss = 0.05 * severity * float(rng.uniform(0.5, 1.5))
        state.communication_health -= loss
        return loss

run = st.run({
    "name": "radio",
    "engine": {"max_steps": 100},
    "scenario": {"radiation": "none", "fault_types": ["RADIO_DEGRADATION"],
                 "injections": [{"step": 20, "fault": "RADIO_DEGRADATION", "severity": 2}]},
    "seeds": {"start": 0, "count": 3},
    "controllers": ["no_action"],
})
print(run.faults[["seed", "fault", "step", "outcome"]])
```

No action in the simulator repairs the radio, so the outcome is `unrecovered`.

## First paired comparison

All controllers in a run meet the same faults, so STRATOS compares them seed by seed. That removes
most of the luck.

```python
run = st.compare(["diagnose_first"], radiation="storm", episodes=10, max_steps=300)
difference = st.results(run)["diagnose_first"]["versus"]["metrics"]["recovery_rate"]
print(difference["mean"], difference["ci95"])
```

If the interval contains 0, this experiment does not show a difference. Use more episodes, and keep
the seeds you test on apart from the ones you tune on.

## First PPO experiment

Needs `pip install -e ".[rl]"`. This trains for 5,000 steps, which only shows that the pieces work;
a useful policy needs far more.

```bash
python training/train_ppo.py --profile medium --timesteps 5000 --max-steps 300 --seed 1 --save-path runs/models/first
stratos compare ppo:runs/models/first --episodes 3 --max-steps 300
```

## First dataset export

Each run stores a public log and, in separate files, the hidden truth.

```python
import pandas as pd

print(run.steps[["controller_id", "seed", "t", "action_name", "obs_battery_soc"]].head())
truth = pd.read_parquet(run.path / "audit.parquet")
print(truth[["seed", "t", "battery_level", "seu_flag"]].head())
```

`stratos export RUN DIR` writes CSV files. It leaves out the hidden truth unless you add `--audit`.
See [Data schema](data.md) for the columns.
