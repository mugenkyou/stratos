# STRATOS

A satellite simulator for studying fault detection, isolation and recovery (FDIR). Radiation
causes faults, a controller sees noisy telemetry and picks one of eight actions, and STRATOS
measures whether the spacecraft really recovered.

It includes a seeded simulator, Gymnasium and OpenEnv interfaces, rule-based, PPO, causal and
language-model controllers, a benchmark with paired statistics, and a dashboard with a 3D view.

> **Licence:** proprietary, all rights reserved. See [LICENSE](LICENSE). You need written
> permission to use, copy or change this software.

STRATOS combines two earlier projects: the original STRATOS (causal control and PPO research)
and TITAN (diagnosis, language-model agents, missions and the 3D dashboard). This repository is
the only one you need. Documents from before the merge are in [docs/history](docs/history/README.md).

## Install

Python 3.10 or later.

```bash
git clone https://github.com/mugenkyou/stratos
cd stratos
pip install -e ".[all]"
```

| Extra | Adds |
|---|---|
| (none) | simulator, Gymnasium interface, baselines, runner, benchmark, `stratos` command |
| `rl` | PPO training and checkpoints (Stable-Baselines3, PyTorch) |
| `causal` | causal graph discovery (causal-learn) |
| `llm` / `llm-local` | OpenAI-compatible endpoints / local Transformers models |
| `openenv` | OpenEnv server and client |
| `lab` | dashboard server |
| `panel` | the older Streamlit training panel |
| `all` | rl, causal, llm, openenv and lab |
| `dev` | everything in `all`, plus the test tools |

For a CUDA build of PyTorch, install it first from <https://pytorch.org>. The dashboard pages
need Node.js 20 or later to build:

```bash
cd visualization/frontend && npm ci && npm run build
```

## Quick start

Compare controllers on the same faults:

```bash
stratos compare heuristic rule_privileged --radiation storm --episodes 10 --workers 4
```

Use the environment directly:

```python
from stratos.environment import FaultInjector, StratosGymEnv
from stratos.environment.fault_injection import get_profile

env = StratosGymEnv(fault_injector=FaultInjector(get_profile("medium")))
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(7)    # diagnose
print(info["diagnosis"])
```

Describe an experiment in a file and run it with `stratos run experiment.yaml`:

```yaml
name: one-latchup
engine: {preset: default_v1, max_steps: 300}
scenario:
  radiation: none
  injections: [{step: 50, fault: LATCH_UP, severity: 3}]
seeds: {start: 0, count: 5}
controllers: [no_action, heuristic]
reference: no_action
```

## Architecture

```
 dashboard (server/dashboard.py)      command line (cli.py)      benchmark (bench.py)
                    \                         |                        /
                     runner/  manifest -> scenario -> execute -> store.py -> metrics.py
                                              |
      controllers/  baselines, ppo, causal, llm        interface/  OpenEnv, text prompts
                                              |
      environment/  gym_env -> stratos_env -> faults, actions, physics, diagnosis, telemetry
                                              |
                              contracts.py   rewards/   tasks/   graders/
```

| Path | Content |
|---|---|
| `stratos/contracts.py` | observation and action contracts, checkpoint checks |
| `stratos/environment/` | the simulator and the Gymnasium environment |
| `stratos/runner/`, `store.py`, `metrics.py`, `bench.py` | experiments, logs, statistics, suites |
| `stratos/controllers/` | every controller behind one interface |
| `stratos/causal/`, `stratos/agents/` | causal discovery and equations; language-model agents |
| `stratos/tasks/`, `stratos/graders/` | the three missions and their historical scores |
| `stratos/interface/`, `stratos/server/` | OpenEnv adapter and server, dashboard server |
| `stratos/research/`, `stratos/ui/` | datasets, the original experiment runner, Streamlit panel |
| `training/`, `configs/` | PPO and causal training |
| `visualization/frontend/` | dashboard pages |

## Simulator

Each step: scheduled or random faults hit the true state, the action is applied, the physics
advance, flags and failure limits are checked, and telemetry is produced.

**Actions (`action_v1`).** An invalid action raises an error and leaves the episode unchanged.

| ID | Command | Effect |
|---|---|---|
| 0 | `no_action` | nothing |
| 1 | `reset` | restores computer health; costs link quality |
| 2 | `memory_scrub` | repairs memory |
| 3 | `load_shedding` | lowers load, current and heat |
| 4 | `power_cycle` | restores bus voltage; costs charge, raises current |
| 5 | `thermal_throttle` | cools the computer |
| 6 | `isolate` | contains a severe fault; costs link quality |
| 7 | `diagnose` | returns a noisy report about the most severe active fault |

**Faults.** Single-event upset, latch-up, thermal runaway, memory corruption and power fault,
each with severity 1 to 3. Radiation profiles: `low`, `medium`, `high`, `storm`.

**Physics presets.** The two projects used different memory coefficients. The preset is always
named and recorded, so the difficulty never changes silently.

| Preset | Upset damage | Scrub repair | Origin |
|---|---|---|---|
| `classic_v1` | 0.08 | 0.20 | STRATOS |
| `default_v1` (default) | 0.01 | 0.50 | TITAN |

**Limits of the model.** Values are normalised to 0..1 and were tuned by hand; they are not
calibrated against flight data. The code keeps two batteries and two computer temperatures from
different project phases. The ones that end a mission (`battery_level`, `temperature`) and
`cpu_health` have no sensor, so telemetry controllers cannot see an upset or the exact failure
margin. `battery_level` never recharges. `power_temperature` saturates in long episodes.

### Observations

| Contract | Track | Fields |
|---|---|---|
| `obs_v1` (11) | telemetry | seven noisy sensors, battery change, thermal gradient, memory drift, episode progress |
| `privileged_v1` (13) | privileged | the seven true values, five true fault flags, recent fault count |

Controllers on the telemetry track see what a spacecraft could measure. The privileged track is
for reference policies only, and its results are always reported in a separate table.

### Rewards

`v1`, `v2` (default) and `v3` live in `stratos/rewards/`. Gymnasium and OpenEnv call the same
function, and every log records the version. The reward is computed from the true state, so the
runner never shows it to a controller. No recovery metric depends on it.

## Gymnasium and OpenEnv

`StratosGymEnv` is a standard Gymnasium environment. The same seed gives the same episode.

```bash
stratos-openenv                                        # port 7860
docker build -t stratos . && docker run -p 7860:7860 stratos
```

```python
from stratos.interface.client import StratosEnvClient
from stratos.interface.models import StratosAction

with StratosEnvClient(base_url="http://localhost:7860").sync() as client:
    client.reset(seed=0)
    result = client.step(StratosAction(command="diagnose"))
```

Settings: `STRATOS_RADIATION`, `STRATOS_PRESET`, `STRATOS_REWARD`, `STRATOS_MAX_STEPS`,
`STRATOS_MAX_SESSIONS`, `STRATOS_HOST`, `PORT`.

## Controllers

| Name | Track | Notes |
|---|---|---|
| `no_action`, `random` | telemetry | baselines |
| `heuristic` | telemetry | acts on out-of-range sensors |
| `heuristic_v1` | telemetry | the original thresholds; resets a healthy computer when its load is low |
| `ppo:PATH` | from the checkpoint | needs the `.contract.json` file saved by training |
| `causal_sensor:PATH` | telemetry | causal policy with fault flags estimated from sensors |
| `llm`, `llm_agents` | telemetry | one prompt, or diagnosis then recovery with memory |
| `rule_privileged` | privileged | rules on the true fault flags |
| `causal:PATH` | privileged | the original causal policy, reads true flags and state |
| `ppo_legacy:PATH` | privileged | original 13-field, 7-action checkpoints |

To add your own, subclass `stratos.controllers.Controller`, implement `act(obs, info)` and
register it with `@register_controller("name")`.

### PPO

```bash
python training/train_ppo.py configs/ppo_medium.yaml
python training/train_ppo.py --profile high --timesteps 500000 --seed 11 --save-path runs/models/mine
stratos compare ppo:runs/models/mine
```

### Causal control

```bash
python training/train_pure_causal.py configs/causal_curriculum.yaml --track telemetry
```

The curriculum collects telemetry, learns a graph with the PC algorithm, fits linear equations
and ranks actions by predicted effect. The policy file records whether its graph was learned or
is the hand-written fallback. Known limit: newly learned graphs give the fault flags no parents,
so the ranking depends mostly on the hand-written table of action effects.

### Language models

```bash
OPENAI_API_KEY=... python inference.py --model openai --model-name MODEL
python inference.py --model transformers --model-name Qwen/Qwen3-1.7B --adapter PATH
```

Prompts contain telemetry only. A failed or unreadable reply becomes `no_action` and is counted.
The model name is recorded with every run. The Qwen3 adapter trained for TITAN is private and is
not part of this repository; the training notebook is in `notebooks/`.

## Experiments and data

`stratos run`, `compare` and `bench` write one directory per run:

| File | Content |
|---|---|
| `run.json` | the resolved manifest, versions, commit, hardware, checksums |
| `steps.parquet` | public log: telemetry, actions, diagnosis replies, rewards, decision time |
| `audit.parquet` | hidden truth: simulator state and flags |
| `faults.parquet` | hidden truth: each fault, its severity and its outcome |
| `results.json` | metrics, recomputable with `stratos verify RUN` |

A stopped run keeps its finished episodes; continue it with `stratos run FILE --resume RUN`.
`stratos export RUN DIR` writes CSV, without the hidden truth unless you add `--audit`.

Training datasets come from `stratos.research.dataset` (CSV and Parquet, schema version 2).
`telemetry_causal_rl.csv` and `.pkl` are historical, and were recorded with the state reset bug
described in [docs/history](docs/history/README.md). Pickle files and PPO checkpoints can run
code when loaded: only open files you trust.

## Benchmark

```bash
stratos bench heuristic ppo:PATH causal_sensor:PATH --workers 6 --out runs/bench
```

The `radiation-grid-v1` suite has 4 radiation profiles x 2 physics presets x 30 held-out seeds
(1000 to 1029) = 240 episodes per controller, with at most 1,000 steps each.

- **Same faults for everyone.** Faults are drawn from the seed before the episode, so a
  controller cannot change which faults it meets.
- **Recovery is verified.** A fault counts as recovered when every variable it damaged is back
  to its earlier value or its normal limit, and stays there for 5 steps. Taking an action
  earns nothing. Faults that did no damage are left out. Faults that stay unresolved count
  against the controller, and so do faults scheduled after it lost the spacecraft.
- **Compare with `no_action`.** Some faults fade without help.
- **Uncertainty.** 95% bootstrap intervals over seeds; differences are paired by seed.
- **Failures count.** An episode that ends in an error counts as lost and is reported.

### Results

<!-- results -->

## Dashboard

```bash
stratos serve                                   # http://localhost:8000
stratos serve --controller heuristic --controller ppo:runs/models/mine
```

![Dashboard](docs/images/dashboard.png)

The **sandbox** runs one live episode. You can inject faults, change the radiation and pick a
controller. Injected faults go through the simulator like any other fault, and "verified
recoveries" uses the benchmark's rule.

A **stored run** opens read-only: `http://localhost:8000/?run=RUN&controller=NAME&seed=N`. Add
`&audit=1` to show the true fault flags. `stratos serve --read-only` turns the sandbox off.

The server listens on this computer only and has no login. Use `--host` only on a network you
trust. For page development, run `npm run dev` in `visualization/frontend` next to the server.

## Checkpoint compatibility

| File | Loads as |
|---|---|
| PPO from this version | `ppo:PATH`; its contract is checked against the network's real shape |
| `models/fdir_standard_seed42.zip` | `ppo_legacy:PATH`, privileged track |
| `models/causal/causal_policy_*.pkl` | `causal:PATH`, privileged track |
| any other combination | refused with an explanation; inputs are never padded or reordered |

## Tests

```bash
pip install -e ".[dev]" && pytest
```

