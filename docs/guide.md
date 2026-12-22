# Guide

How the simulator behaves, and how to control, extend and connect to it.

## Simulation dynamics

All quantities are fractions between 0 and 1, and all rates are per step. A step has no fixed length
in seconds.

!!! warning "Not calibrated"
    Every coefficient was tuned by hand by the STRATOS authors so that episodes are
    interesting. None comes from a datasheet or flight data.

### Telemetry variables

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

The two presets come from two earlier versions of STRATOS. The preset is recorded with every run. A manifest
can replace single coefficients with `engine.physics`.

### Mission variables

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

### Limits

{{ limits }}

## Fault models

{{ fault_types }}

"Before" is the value just ahead of the fault. A fault is recovered when every rule holds for five
steps in a row. Chances are per step; `rate` and `intensity` come from the radiation profile.

Each fault has a severity from 1 to 3 that multiplies its size by 1, 1.5 or 2. Several faults can
happen in one step. A sixth type, `TELEMETRY_CORRUPTION`, only adds sensor noise and never changes
the spacecraft.

### Outcomes

| Outcome | Meaning |
|---|---|
| `recovered` | the damage was out of range and came back |
| `unrecovered` | still out of range when the episode ended |
| `absorbed` | never out of range, so there was nothing to recover; left out of the rate |
| `not_reached` | scheduled for after the spacecraft was lost; counts as not recovered |

### Radiation profiles

{{ profiles }}

`original_v1` and `rebalanced_v1` are older profile sets, kept so that old results can be repeated.

### Schedules

With `schedule: external` (the default) the faults are drawn from the seed before the episode, at the
rates of a fixed reference state. Every controller then meets the same faults. With
`state_dependent` they are drawn as the state evolves, so a controller's own actions change them and
runs are not paired.

To add a fault, see [First fault model](getting-started.md#first-fault-model).

## Observations and actions

The layouts have version numbers. Changing a field or its order needs a new version, and a checkpoint
trained on another layout is refused, never padded or reordered.

### Observations

{{ observations }}

Telemetry has sensor noise that grows with radiation. The privileged layout has the true values.

### Actions: `action_v1`

{{ actions }}

An action is an ID or a command name. Anything else raises an error and leaves the episode unchanged.
The `reset` command restarts a subsystem; it does not restart the episode.

## Diagnosis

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

### Noise

Each field is corrupted on its own with probability `diagnosis_noise`: 20% by default, 0 to 40% in the
benchmark. A corrupted field is replaced by a random value and nothing marks it. The truth and the
names of the corrupted fields go to the audit log. `diagnosis_accuracy` measures the reports apart
from recovery.

### What counts as active

`scenario.diagnosis_model` decides it:

- **`damage_v2`** (default): a fault whose damage is still out of range, by the same rules that score
  recovery, or whose flag is up.
- **`flags_v1`**: only a fault whose flag is up. Most flags last one step, so a report one step later
  says `none` while the damage remains. Runs made before this setting existed used this model, and so
  does the `radiation-grid-v1` suite.

Damage that a mission starts with has no fault event, so `damage_v2` does not report it.

## Reward functions

Rewards are for training. No recovery metric depends on them, and the runner never shows them to a
controller, because they are computed from hidden state.

| Version | Per step | When the spacecraft is lost |
|---|---|---|
| `v1` | 1 - action cost | -50 |
| `v2` (default) | 1.5 uptime - 1.0 fault severity - 0.1 energy - 0.5 recovery latency - 0.05 action cost | -30 |
| `v3` | v2 with recovery latency at 2.0, and penalties for harmful and unnecessary actions | -30 |

The terms of `v2` and `v3` lie between 0 and 1 before weighting. *Uptime* is 1 when no fault flag is up.
*Recovery latency* is the distance of two temperatures and the battery from their nominal values.

Running out of steps is not a failure and has no penalty. The definitions never change; a correction
gets a new version. `v3` has a known defect: its severity term looks for a field with the wrong name
and is always 0.

Each component is in the public log as `reward_*`. To add a reward, use `st.register_reward`.

## Gymnasium and OpenEnv

### Gymnasium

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

### OpenEnv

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

## Controllers

{{ controllers }}

Write a controller as `NAME`, `NAME:PATH` for a file, or `ID=NAME:PATH` to choose its label in the
results: `stratos compare a=ppo:models/one b=ppo:models/two`.

### The interface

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

### Checkpoints

| File | Loads as |
|---|---|
| PPO from this version | `ppo:PATH`; its layout is checked against the network |
| `models/fdir_standard_seed42.zip` | `ppo_legacy:PATH`, privileged |
| `models/causal/causal_policy_*.pkl` | `causal:PATH`, privileged |

Pickle files and PPO checkpoints can run code when they are opened. Only use files you trust.

## PPO

```bash
python training/train_ppo.py configs/ppo_medium.yaml
python training/train_ppo.py --profile high --timesteps 500000 --seed 11 --save-path runs/models/mine
stratos compare ppo:runs/models/mine
```

There are configurations for `low`, `medium`, `high` and `storm`; options on the command line replace
their values. Training writes a `.contract.json` file next to the checkpoint with the observation,
action, reward and physics versions. `ppo:` needs it.

The network is a multilayer perceptron. There is no recurrent policy yet; it would need the
`sb3-contrib` package.

!!! warning "Not a strong baseline"
    The three policies in `models/ppo_obs_v1_high` (500,000 steps each) lose the spacecraft in every
    long storm, and only one of them beats `no_action` on the Hard track. They act often, and every action except `diagnose` uses battery charge that they cannot
    see. The [results](results.md) have the numbers.

Train on seeds below 1000. The benchmark uses seeds from 1000 up.

## Causal modelling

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

## Language models

| Controller | How it works |
|---|---|
| `llm` | one prompt per step, one command in reply |
| `llm_agents` | a diagnosis agent, then a recovery agent, with a memory of five steps |

| Backend | For |
|---|---|
| `mock` | tests: no model, no network |
| `openai` | any OpenAI-compatible endpoint, also a local one through `base_url` |
| `transformers` | a local model, optionally with a LoRA adapter |

```yaml
name: llm-trial
engine: {max_steps: 50}
seeds: {start: 0, count: 2}
controllers:
  - no_action
  - {spec: llm, id: small, params: {backend: openai, model: MODEL, timeout_s: 20, max_retries: 1}}
reference: no_action
```

The key is read from the environment variable in `api_key_env` (`OPENAI_API_KEY` by default). A manifest
that contains a key is refused. If `base_url` is not on your own computer, add it to the environment variable
`STRATOS_LLM_URLS` (separate several with commas). Otherwise a manifest from someone else could send your key to their
server.

Prompts contain telemetry and diagnosis reports only. A request has a timeout and a limited number of
retries. If it still fails, or the reply has no command, the action is `no_action` and the log records the
error and that the reply was not valid. The logs also record token counts and the model name.

The project's Qwen3 adapter is private. It is not in this package and has no benchmark result here.

## Plugins

| Decorator or function | Adds |
|---|---|
| `st.register_controller(name, track)` | a controller |
| `st.register_fault(name)` | a fault |
| `st.register_preset(name, inherits, **coefficients)` | a physics preset |
| `st.register_metric(name)` | a metric, computed from the logs |
| `st.register_reward(version)` | a reward function |
| `st.register_mission(name, task, grader)` | a mission with a starting state and a score |

A plugin module must say which contract it was written for:

```python
STRATOS_CONTRACT = "obs_v1/action_v1"
```

STRATOS refuses a plugin for another contract, and undoes everything a plugin registered if it fails while
loading.

### Three ways to load one

- **One file:** `stratos compare mine --plugin my_plugin.py`
- **A module:** set `STRATOS_PLUGINS=my_module`
- **A package:** declare an entry point, and it loads whenever the package is installed:

```toml
[project.entry-points."stratos.plugins"]
example = "stratos_example_plugin"
```

`examples/stratos-example-plugin` is a complete package with every kind of extension. `stratos plugins` lists
what was found. Each run records the plugins and versions it used.

A plugin is ordinary Python code with your permissions. Only install plugins you trust.

## STRATOS Lab

```bash
stratos serve
stratos serve --controller heuristic --controller mine=ppo:runs/models/mine
```

Open <http://localhost:8000/lab.html>. In a source checkout, [build the pages](getting-started.md#browser-pages) first.

![Results and telemetry of two strategies](images/lab.png)

1. **Configure.** Choose the physics, the starting state, the faults or a benchmark track, the diagnosis
   noise, the seeds and two strategies.
2. **Run both.** The page shows progress. You can open episodes that both strategies have finished while the
   others still run, or cancel; finished episodes are kept.
3. **Compare.** The table shows each metric with its interval, and the difference paired by seed.
4. **Replay.** Pick an episode and move through it. The charts share one step marker. The cards show the
   action, the reason, the diagnosis and the reward terms. *Show hidden truth* adds the faults, their outcome
   and the variables without a sensor.
5. **Export.** Download the settings, the results and the logs. `stratos run manifest.json` repeats the run.

A run started from a benchmark track uses that track's scenario with your seeds. It is an experiment, not an
official benchmark result. Those come from `stratos bench` only.

The **live sandbox** at `/` shows one spacecraft in 3D and lets you inject faults while it runs. Its results are
not stored.

### Lab limits

One run at a time, up to four waiting. A run may have 200 episodes, 5,000 steps per episode, 500,000 steps in
total and 30 minutes. Use the command line for more.

Browsers choose controllers from the list you start the server with. They cannot send code or file paths. There
is no login, so the server listens on this computer only; see [Security](https://github.com/mugenkyou/stratos/blob/main/SECURITY.md). `--read-only` serves stored
runs and starts nothing.

### API

| Request | Does |
|---|---|
| `GET /api/options` | everything the form offers, and the limits |
| `POST /api/runs` | start an experiment; returns `run_id` |
| `GET /api/runs`, `GET /api/runs/ID` | stored runs; settings and results of one |
| `GET /api/runs/ID/status`, `/events` | progress once, or as server-sent events |
| `POST /api/runs/ID/cancel` | stop it |
| `GET /api/runs/ID/episode?controller=&seed=&audit=` | one episode as columns |
| `GET /api/runs/ID/files/NAME` | download a file |
