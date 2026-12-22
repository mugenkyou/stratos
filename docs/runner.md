# Experiment runner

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

## What it guarantees

- **Repeatable.** The same manifest and seed give the same episode, with any number of workers.
  Decision times and language models are the exceptions.
- **Paired.** Every controller meets the same starting states and faults.
- **Isolated.** A controller that fails ends its own episode only. The failure is counted.
- **Resumable.** A stopped run keeps its finished episodes. Results of a partial run are marked.
- **Checked.** `run.json` has a checksum for every log file, and opening a run compares them.

The time limit `episode_timeout_s` is checked between steps. A controller that never returns from `act`
is not interrupted by it; the Lab ends such a run from outside.
