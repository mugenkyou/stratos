# Architecture

```text
 STRATOS Lab (server/lab.py)    command line (cli.py)    Python (api.py)    benchmark (bench.py)
                     \                    |                  |                 /
                      runner/   manifest -> scenario -> execute -> store.py -> metrics.py
                                                |
        controllers/  baselines, ppo, causal, llm          interface/  OpenEnv, text prompts
                                                |
        environment/  gym_env -> stratos_env -> faults, actions, physics, diagnosis, telemetry
                                                |
                                contracts.py   rewards/   tasks/   graders/
```

Everything that produces a result goes through one runner. The Lab starts `stratos run` in a separate
process, the benchmark is a list of manifests, and `st.compare` builds a manifest.

| Path | Content |
|---|---|
| `stratos/contracts.py` | observation and action layouts, checkpoint checks |
| `stratos/environment/` | the simulator and the Gymnasium environment |
| `stratos/runner/`, `store.py`, `metrics.py` | experiments, logs, statistics |
| `stratos/bench.py`, `leaderboard.py` | benchmark suites, entries and their checks |
| `stratos/controllers/` | every controller behind one interface |
| `stratos/causal/`, `stratos/agents/` | causal discovery and equations; language-model agents |
| `stratos/tasks/`, `stratos/graders/` | the missions and their historical scores |
| `stratos/interface/`, `stratos/server/` | OpenEnv adapter; Lab and live view |
| `stratos/plugins.py` | extensions from other packages |
| `stratos/research/`, `stratos/ui/` | datasets, the first experiment runner, the Streamlit panel |
| `visualization/frontend/` | source of the browser pages |

## One step

1. Scheduled or random faults change the true state.
2. The action is applied. An invalid action raises an error before anything changes.
3. The physics advance.
4. Fault flags and mission limits are checked.
5. The sensors produce noisy telemetry.

Random numbers come from separate streams for physics, faults, sensors, diagnosis and the starting
state, all derived from the episode seed. A controller therefore cannot change which faults it meets.

## What a controller may know

A telemetry controller receives the public observation, the step number and its own diagnosis
replies. It never receives the reward, because the reward is computed from hidden state. Controllers
that read hidden state are on the *privileged* track and are always listed separately.
