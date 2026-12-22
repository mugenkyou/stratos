# Gymnasium and OpenEnv

## Gymnasium

| ID | Scenario |
|---|---|
| `Stratos/FaultRecovery-v1` | radiation faults; `radiation="medium"` by default |
| `Stratos/FaultRecovery-Hard-v1` | one to four faults together, random start |

```python
import gymnasium as gym
import stratos

env = gym.make("Stratos/FaultRecovery-Hard-v1", max_steps=300, diagnosis_noise=0.1)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(7)
print(info["diagnosis"]["top_fault"])
```

Every key of the manifest's `scenario` section is accepted, and so are `preset`, `max_steps`, `reward`
and `track`. `terminated` means the spacecraft was lost; `truncated` means the steps ran out.
`reset(seed=N)` gives the same episode as seed N in a run with the same settings.

`info` contains hidden state for research. Do not feed it to a policy that should use telemetry only.

## OpenEnv

```bash
stratos-openenv    # port 7860
```

```py
from stratos.interface.client import StratosEnvClient
from stratos.interface.models import StratosAction

with StratosEnvClient(base_url="http://localhost:7860").sync() as client:
    client.reset(seed=0)
    result = client.step(StratosAction(command="diagnose"))
```

It returns the same observations and rewards as the Gymnasium environment. Settings:
`STRATOS_RADIATION`, `STRATOS_PRESET`, `STRATOS_REWARD`, `STRATOS_MAX_STEPS`, `STRATOS_MAX_SESSIONS`,
`STRATOS_HOST` and `PORT`.
