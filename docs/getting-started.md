# Getting started

## Installation

Python 3.10 or later on Linux, macOS or Windows. The package is not on PyPI yet; install it from the
repository:

```bash
git clone https://github.com/mugenkyou/stratos
cd stratos
pip install -e .
```

The core needs no GPU, Node.js or Docker. Extras add the rest, for example `pip install -e ".[rl,lab]"`:

| Extra | Adds |
|---|---|
| `rl` | PPO training and checkpoints (Stable-Baselines3, PyTorch) |
| `causal` | causal graph discovery (causal-learn) |
| `llm`, `llm-local` | OpenAI-compatible endpoints, local Transformers models |
| `openenv` | OpenEnv server and client |
| `lab` | STRATOS Lab and the live view |
| `panel` | the older Streamlit training panel |
| `all` | rl, causal, llm, openenv and lab |
| `dev`, `docs` | tools for tests, and for these pages |

For a CUDA build of PyTorch, install PyTorch first from <https://pytorch.org>.

### Quick check

```bash
stratos compare heuristic diagnose_first --radiation high --episodes 5
```

This runs both controllers and `no_action` on the same faults, prints a table with 95% intervals and stores everything
in `runs/`.

### Browser pages

A release wheel contains the built pages. In a source checkout, build them once with Node.js 20.19, or 22.12 or later:

```bash
cd visualization/frontend && npm ci && npm run build && cd ../..
stratos serve
```

Then open <http://localhost:8000> for the 3D simulator or <http://localhost:8000/lab.html> for the Lab. This needs the
`lab` extra.

### Docker

```bash
docker build -t stratos .
docker run -p 7860:7860 stratos                                          # OpenEnv server
docker run -p 127.0.0.1:8000:8000 stratos stratos serve --host 0.0.0.0   # STRATOS Lab
```

## Tutorials

Every example in this section runs in the test suite. The first notebook version is in
`notebooks/tutorial.ipynb` and works in Google Colab.

### First simulation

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

### First custom controller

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

### First fault model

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

### First paired comparison

All controllers in a run meet the same faults, so STRATOS compares them seed by seed. That removes
most of the luck.

```python
run = st.compare(["diagnose_first"], radiation="storm", episodes=10, max_steps=300)
difference = st.results(run)["diagnose_first"]["versus"]["metrics"]["recovery_rate"]
print(difference["mean"], difference["ci95"])
```

If the interval contains 0, this experiment does not show a difference. Use more episodes, and keep
the seeds you test on apart from the ones you tune on.

### First PPO experiment

Needs `pip install -e ".[rl]"`. This trains for 5,000 steps, which only shows that the pieces work;
a useful policy needs far more.

```bash
python training/train_ppo.py --profile medium --timesteps 5000 --max-steps 300 --seed 1 --save-path runs/models/first
stratos compare ppo:runs/models/first --episodes 3 --max-steps 300
```

### First dataset export

Each run stores a public log and, in separate files, the hidden truth.

```python
import pandas as pd

print(run.steps[["controller_id", "seed", "t", "action_name", "obs_battery_soc"]].head())
truth = pd.read_parquet(run.path / "audit.parquet")
print(truth[["seed", "t", "battery_level", "seu_flag"]].head())
```

`stratos export RUN DIR` writes CSV files. It leaves out the hidden truth unless you add `--audit`.
See [Data schema](research.md#data-schema) for the columns.

## Command line

| Command | Does |
|---|---|
| `stratos compare` | runs controllers on the same faults and prints a table |
| `stratos run` | runs an experiment file |
| `stratos verify`, `stratos export` | recomputes stored results; writes CSV files |
| `stratos bench`, `stratos leaderboard`, `stratos submit` | the fixed benchmark |
| `stratos serve` | the Lab and the live 3D simulator |
| `stratos controllers`, `stratos plugins` | lists what is available |

Every option is in the [Reference](reference.md#command-line). To run the three missions with a language model, see
`inference.py`.

## Troubleshooting

| Problem | What to do |
|---|---|
| `the server needs: pip install "stratos-fdir[lab]"` | Install the extra: `pip install -e ".[lab]"`. |
| The browser shows "Not Found" | The pages are not built, or another program uses port 8000. [Build the pages](#browser-pages), or try `stratos serve --port 8050`. |
| `npm run build` fails | Check `node --version`. It must be 20.19, or 22.12 or later. |
| A PPO checkpoint is refused | It needs the `.contract.json` file saved next to it. Older checkpoints load with `ppo_legacy`. |
| Recovery is `n/a` | No fault did lasting damage. Use more episodes, more steps or stronger radiation. |
| Two runs differ | Compare their manifests. Decision times and language models are never exactly repeatable. |
