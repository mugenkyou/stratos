# Controllers

{{ controllers }}

Write a controller as `NAME`, `NAME:PATH` for a file, or `ID=NAME:PATH` to choose its label in the
results: `stratos compare a=ppo:models/one b=ppo:models/two`.

## The interface

```python
import stratos as st

class Mine(st.Controller):
    def reset(self, seed=None):
        """Called before each episode. Take all randomness from this seed."""

    def act(self, obs, info):
        now = self.read(obs)                 # values by name
        report = info["diagnosis"]           # reply to a diagnose on the step before, or None
        return "thermal_throttle" if now["cpu_temperature"] > 0.7 else "no_action"
```

`decision` can return a small dictionary, such as a reason or a belief, that is stored with each step
and shown in the Lab.

An exception or an invalid action ends the episode with status `error`. It counts as lost, and nothing
is retried or replaced.

## Checkpoints

| File | Loads as |
|---|---|
| PPO from this version | `ppo:PATH`; its layout is checked against the network |
| `models/fdir_standard_seed42.zip` | `ppo_legacy:PATH`, privileged |
| `models/causal/causal_policy_*.pkl` | `causal:PATH`, privileged |

Pickle files and PPO checkpoints can run code when they are opened. Only use files you trust.
