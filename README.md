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

Mean over 240 episodes with a 95% interval. Run from commit `f5995b5`; every number is in
[benchmarks/results/radiation-grid-v1.json](benchmarks/results/radiation-grid-v1.json).

**Telemetry track**

| Controller | Recovery | Recovery vs no_action | Survival | Min battery | Unsafe actions |
|---|---|---|---|---|---|
| heuristic | 0.375 [0.333, 0.418] | +0.090 [+0.073, +0.109] | 1.000 [1.000, 1.000] | 0.456 [0.451, 0.461] | 0.0000 [0.0000, 0.0000] |
| no_action | 0.285 [0.236, 0.332] | reference | 1.000 [1.000, 1.000] | 0.466 [0.461, 0.471] | 0.0000 [0.0000, 0.0000] |
| heuristic_v1 | 0.179 [0.138, 0.223] | -0.106 [-0.151, -0.066] | 0.212 [0.087, 0.350] | 0.435 [0.409, 0.464] | 0.0049 [0.0038, 0.0063] |
| causal_sensor | 0.171 [0.133, 0.210] | -0.114 [-0.134, -0.095] | 0.242 [0.179, 0.308] | 0.574 [0.556, 0.592] | 0.0034 [0.0030, 0.0037] |
| ppo_s11 | 0.160 [0.122, 0.202] | -0.124 [-0.165, -0.086] | 0.000 [0.000, 0.000] | 0.217 [0.215, 0.218] | 0.0000 [0.0000, 0.0000] |
| ppo_s12 | 0.076 [0.052, 0.103] | -0.208 [-0.252, -0.166] | 0.000 [0.000, 0.000] | 0.214 [0.212, 0.216] | 0.0000 [0.0000, 0.0000] |
| ppo_s13 | 0.045 [0.027, 0.067] | -0.239 [-0.284, -0.195] | 0.000 [0.000, 0.000] | 0.210 [0.206, 0.212] | 0.0000 [0.0000, 0.0000] |
| random | 0.015 [0.005, 0.028] | -0.269 [-0.315, -0.224] | 0.000 [0.000, 0.000] | 0.441 [0.379, 0.501] | 0.2668 [0.2318, 0.3067] |

**Privileged track**

| Controller | Recovery | Recovery vs no_action | Survival | Min battery | Unsafe actions |
|---|---|---|---|---|---|
| rule_privileged | 0.354 [0.315, 0.395] | +0.059 [+0.002, +0.118] | 0.138 [0.083, 0.196] | 0.118 [0.105, 0.132] | 0.0024 [0.0018, 0.0031] |
| causal_v2 | 0.294 [0.242, 0.350] | +0.015 [-0.033, +0.064] | 0.517 [0.475, 0.567] | 0.232 [0.215, 0.249] | 0.0005 [0.0003, 0.0006] |
| causal_historical | 0.274 [0.225, 0.323] | -0.011 [-0.022, -0.000] | 0.738 [0.713, 0.762] | 0.287 [0.273, 0.300] | 0.0000 [0.0000, 0.0000] |
| ppo_historical | 0.261 [0.210, 0.313] | -0.023 [-0.036, -0.011] | 0.821 [0.787, 0.850] | 0.369 [0.357, 0.380] | 0.0000 [0.0000, 0.0000] |

`ppo_s11` to `ppo_s13` are three training seeds of the same recipe (500,000 steps, `high`
radiation). `causal_sensor` and `causal_v2` were trained with this version. The `_historical`
controllers are the original STRATOS checkpoints.

What the numbers say:

- `heuristic` is the only telemetry controller that beats taking no action. It scrubs memory
  when memory drops and otherwise waits.
- **The new PPO policies are worse than doing nothing.** They lose the spacecraft in every
  episode. The recipe needs work before PPO is a useful baseline here.
- Every action except `diagnose` uses charge from `battery_level`, which has no sensor and never recharges.
  Below about 47% the hidden temperature starts to climb, and the mission is lost. Controllers
  that act often fail this way without any warning in their telemetry.
- `causal_v2` cannot be told apart from `no_action` on recovery (the interval includes 0).
  `rule_privileged` recovers slightly more faults but usually loses the spacecraft.
- Most faults in `no_action` episodes either do no lasting damage or fade, so always compare
  against it.

Not run: the Qwen3 agent. Its weights are private and were not available for this benchmark.
Decision times were measured with 8 episodes running in parallel.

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

