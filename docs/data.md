# Data schema

Each run is a directory:

| File | Content |
|---|---|
| `run.json` | resolved manifest and physics, versions, commit, hardware, plugins, episodes, checksums |
| `steps.parquet` | public log: what a controller could see and did |
| `audit.parquet` | hidden truth: the simulator state and flags |
| `faults.parquet` | hidden truth: each fault with its severity and outcome |
| `results.json` | the statistics, which `stratos verify` recomputes |

{{ log_columns }}

Row `t` has the observation at step `t`, the action chosen from it, and the reward and diagnosis that
followed. The last row of an episode has the final observation and no action. `latency_ms` is the time
inside the controller. `decision` is JSON; for a privileged controller it is in the audit log, since it may
quote hidden state.

To train on public data only, use `steps.parquet` without the `reward_*` columns: rewards are computed from
hidden state.

`stratos.research.dataset` writes the older training datasets. `telemetry_causal_rl.csv` and `.pkl` are
historical and contain a simulator error described in `docs/history`.
