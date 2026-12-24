<div align="center">

# STRATOS

**Break a satellite. See which controller can save it.**

A simulator and benchmark for spacecraft fault detection, isolation and recovery.

[Quick start](#quick-start) · [Tutorials](docs/getting-started.md#tutorials) · [Benchmark](#benchmark) · [Documentation](#documentation)

![The live simulator: a satellite orbits Earth while a controller repairs injected faults](docs/images/simulator.png)

</div>

Radiation damages the spacecraft. A controller sees noisy telemetry, never the fault itself, and picks one of
eight actions. STRATOS then checks whether the spacecraft really recovered.

- **Live 3D simulator.** Inject a fault and watch a controller diagnose and repair it.
- **Fair comparisons.** Every controller meets the same faults, and each result has a 95% interval.
- **Bring your own controller.** Rules, PPO, causal models and language models share one small interface.
- **Repeatable.** The same settings and seed give the same episode.

## Research paper protocol

Run `stratos paper evaluate --method heuristic --episodes 10 --seeds 42 --out runs/paper-demo` for a CPU example.
The [paper implementation](docs/paper.md) includes the dual-adapter Qwen3 policy, GRPO and matched PPO trainers,
paired hard scenarios and safety analysis. It has a separate scoring protocol from STRATOS-Bench.

## Compare two strategies

![STRATOS Lab: results and telemetry of two controllers on the same faults](docs/images/lab.png)

STRATOS Lab runs both strategies on the same faults, then lets you replay every step. Here `diagnose_first`
repairs the memory damage in this episode and `heuristic` does not. The table covers all ten episodes.

<details>
<summary><b>Live analysis console</b></summary>

![Live analysis console during a solar storm](docs/images/analysis.png)

</details>

## Install

Python 3.10 or later. The core needs no GPU, Node.js or Docker.

```bash
git clone https://github.com/mugenkyou/stratos
cd stratos
pip install -e ".[lab]"
```

[Installation](docs/getting-started.md#installation) lists the extras (`rl`, `causal`, `llm`, `openenv`, `lab`, `all`),
the build of the browser pages, and Docker.

## Quick start

```bash
stratos compare heuristic diagnose_first --radiation storm --episodes 10 --workers 4
```

The same in Python:

```python
import stratos as st

run = st.compare(["heuristic", "diagnose_first"], radiation="storm", episodes=3, max_steps=200)
print(st.table(run))
```

As a Gymnasium environment:

```python
import gymnasium as gym
import stratos

env = gym.make("Stratos/FaultRecovery-v1", radiation="medium")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(7)    # diagnose
print(info["diagnosis"])
```

In the browser, build the pages once and start the server, then open <http://localhost:8000> for the 3D
simulator or <http://localhost:8000/lab.html> for the Lab:

```bash
cd visualization/frontend && npm ci && npm run build && cd ../..    # once; needs Node.js 20.19, or 22.12 or later
stratos serve
```

## Your own controller

```python
import stratos as st

@st.register_controller("battery_first")
class BatteryFirst(st.Controller):
    def act(self, obs, info):
        if self.read(obs)["battery_soc"] < 0.25:
            return st.Action.LOAD_SHEDDING
        return st.Action.NO_ACTION
```

Faults, metrics, rewards, physics presets and missions are added the same way; see
[Plugins](docs/guide.md#plugins).

## Benchmark

```bash
stratos bench heuristic ppo:PATH --workers 6 --out runs/bench
stratos leaderboard
```

Hard track, 100 episodes per controller, telemetry only:

| Controller | Recovery | Difference from no_action | Survival | Survival in Storm |
|---|---|---|---|---|
| diagnose_first | 0.947 [0.904, 0.981] | +0.665 [+0.585, +0.742] | 100% | 20% |
| ppo_s11 | 0.382 [0.296, 0.471] | +0.108 [+0.021, +0.195] | 100% | 0% |
| heuristic | 0.359 [0.281, 0.439] | +0.077 [+0.035, +0.126] | 100% | 100% |
| no_action | 0.282 [0.207, 0.361] | reference | 100% | 100% |
| ppo_s12 | 0.266 [0.194, 0.343] | -0.013 [-0.060, +0.031] | 100% | 0% |
| ppo_s13 | 0.261 [0.191, 0.336] | -0.019 [-0.064, +0.025] | 100% | 0% |
| causal_sensor | 0.156 [0.101, 0.216] | -0.117 [-0.180, -0.059] | 0% | 0% |
| random | 0.125 [0.066, 0.188] | -0.153 [-0.261, -0.046] | 0% | 0% |

`diagnose_first` is a simple rule that was corrected after trial runs on these seeds, so read it as a reference.
The PPO policies are weak: only one training seed of three beats doing nothing here, and none survives a long storm.

[STRATOS-Bench](docs/research.md#stratos-bench) explains the tracks and how to submit a result.
[Results](docs/results.md) has every table.

## Documentation

| Topic | Pages |
|---|---|
| Start | [Tutorials](docs/getting-started.md#tutorials), [Installation](docs/getting-started.md#installation), [Command line](docs/reference.md#command-line) |
| Simulator | [Architecture](docs/development.md#architecture), [Dynamics](docs/guide.md#simulation-dynamics), [Faults](docs/guide.md#fault-models), [Diagnosis](docs/guide.md#diagnosis), [Rewards](docs/guide.md#reward-functions) |
| Interfaces | [Observations and actions](docs/guide.md#observations-and-actions), [Gymnasium and OpenEnv](docs/guide.md#gymnasium-and-openenv), [Controllers](docs/guide.md#controllers) |
| Experiments | [Runner](docs/research.md#experiment-runner), [Manifest](docs/reference.md#manifest), [Data](docs/research.md#data-schema), [Metrics](docs/research.md#metrics), [STRATOS Lab](docs/guide.md#stratos-lab) |
| Project | [Requirements](docs/history/requirements.md), [Engineering report](docs/history/engineering-report.md), [Decisions](docs/development.md#engineering-decisions), [Security](SECURITY.md), [Contributing](CONTRIBUTING.md) |

`mkdocs serve` shows them as a site and fills in the tables that are generated from the code.

Documents from earlier stages of the project are in [docs/history](docs/history/README.md).

## Tests

```bash
pip install -e ".[dev]" && pytest
```

## Limits and licence

STRATOS is a research simulator. Its physics are normalised, tuned by hand and not calibrated against flight data; see
[Limitations](docs/limitations.md).

STRATOS is released under the [MIT License](LICENSE). Some bundled files have other terms; see
[Third-party notices](THIRD_PARTY_NOTICES.md).
