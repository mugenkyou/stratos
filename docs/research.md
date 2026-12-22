# Research

How to run an experiment that others can trust and repeat.

## Experiment runner

A run is a manifest, a set of seeds and one or more controllers.

```yaml
name: one-latchup
engine: {preset: default_v1, max_steps: 300}
scenario:
  radiation: none
  injections: [{step: 50, fault: LATCH_UP, severity: 3}]
seeds: {start: 0, count: 5}
controllers: [no_action, heuristic]
reference: no_action
runtime: {workers: 4}
```

```bash
stratos run experiment.yaml
stratos verify runs/RUN      # recompute the results from the logs
stratos run experiment.yaml --resume runs/RUN
```

| Python | Does |
|---|---|
| `st.run(manifest)` | run a file, a dictionary or a `Manifest` |
| `st.compare([...])` | build the manifest for a simple comparison and run it |
| `st.load_run(path)` | open a stored run and check its checksums |
| `st.results(run)`, `st.table(run)` | the statistics, as data or as text |

### What it guarantees

- **Repeatable.** The same manifest and seed give the same episode, with any number of workers.
  Decision times and language models are the exceptions.
- **Paired.** Every controller meets the same starting states and faults.
- **Isolated.** A controller that fails ends its own episode only. The failure is counted.
- **Resumable.** A stopped run keeps its finished episodes. Results of a partial run are marked.
- **Checked.** `run.json` has a checksum for every log file, and opening a run compares them.

The time limit `episode_timeout_s` is checked between steps. A controller that never returns from `act`
is not interrupted by it; the Lab ends such a run from outside.

## Metrics

Metrics are computed from the logs only, so anyone can repeat them.

{{ metrics }}

### Statistics

Each metric is computed per episode, then averaged. Intervals are 95% bootstrap intervals over seeds.
Differences are taken seed by seed against the reference controller, then averaged. An episode without
damage has no recovery rate and is left out of that metric; `n` shows how many episodes remain.

An episode that ended in an error counts as not survived.

### Reading a recovery rate

Some faults fade without help, so always compare with `no_action` on the same seeds. Taking an action earns
nothing by itself. Read recovery next to survival: a controller can repair many faults and still lose the
spacecraft.

## STRATOS-Bench

`stratos-bench-1.0` is a fixed set of experiments. Its definition has the fingerprint {{ suite_fingerprint }}, which
is stored with every result. A changed definition gets a new name.

{{ tracks }}

*Hard* is the main ranking. The `noise-*` tracks repeat it with other diagnosis noise and the same faults. The
three mission tracks come from the original projects. Each track has its own table; they are never averaged.

- **Held-out seeds.** Seeds start at 1000. Do not train or tune on them.
- **Same faults for everyone.** Differences are paired by seed, with 95% bootstrap intervals.
- **Recovery is measured.** Every damaged variable must be back in range for five steps. Acting earns nothing.
- **Two references.** `no_action` and `heuristic` always run too.
- **Separate tracks.** Controllers that read hidden state are listed apart from those that use telemetry.
- **Failures count.** An episode that ends in an error counts as lost.

### Run it

```bash
stratos bench mine --plugin my_controller.py --workers 6 --out runs/mine
stratos bench heuristic --episodes 3 --out runs/trial
```

The first command runs the complete benchmark, about 1,100 episodes per controller. Run it again to continue after a
stop. The second is a trial and is marked as incomplete.

### Submit a result

```bash
stratos submit runs/mine mine --author "Your Name" --code https://example.org/code --logs https://example.org/logs
stratos leaderboard --check leaderboard/mine.yaml --logs runs/mine
```

`submit` writes a file and uploads nothing. Add the file to `leaderboard/` in a pull request, with a public link to the
logs. `--check` recomputes the results from the logs, then feeds the logged actions back into the simulator and compares
every value. It therefore finds edited logs too.

An entry starts as `reported`. It becomes `verified` when someone other than its author has repeated it. Checking the logs
does not prove which program chose the actions; repeating the run does.

### The older suite

`radiation-grid-v1` has 4 radiation profiles, 2 physics presets and 30 seeds, 240 episodes per controller in one table.
It keeps the older `flags_v1` diagnosis. See [Results](results.md).

## Data schema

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

`stratos.research.dataset` writes the older training datasets. `data/telemetry_causal_rl.csv` is
historical and contains a simulator error described in `docs/history`.

## Reproducing the published results

[Results](results.md) has the tables. The numbers behind them are in `benchmarks/results/`, and one entry per controller
is in `leaderboard/`. To repeat the run from a source checkout with the `rl` extra:

```bash
stratos bench random diagnose_first ppo_s11=ppo:models/ppo_obs_v1_high/seed11 ppo_s12=ppo:models/ppo_obs_v1_high/seed12 ppo_s13=ppo:models/ppo_obs_v1_high/seed13 causal_sensor=causal_sensor:models/causal_v2/telemetry.json rule_privileged causal_v2=causal:models/causal_v2/privileged.json --workers 8 --out runs/bench-1.0
```

`no_action` and `heuristic` are added automatically. The published run used commit `3a94797`. Everything except decision
times should match.
