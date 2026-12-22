# STRATOS-Bench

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

## Run it

```bash
stratos bench mine --plugin my_controller.py --workers 6 --out runs/mine
stratos bench heuristic --episodes 3 --out runs/trial
```

The first command runs the complete benchmark, about 1,100 episodes per controller. Run it again to continue after a
stop. The second is a trial and is marked as incomplete.

## Submit a result

```bash
stratos submit runs/mine mine --author "Your Name" --code https://example.org/code --logs https://example.org/logs
stratos leaderboard --check leaderboard/mine.yaml --logs runs/mine
```

`submit` writes a file and uploads nothing. Add the file to `leaderboard/` in a pull request, with a public link to the
logs. `--check` recomputes the results from the logs, then feeds the logged actions back into the simulator and compares
every value. It therefore finds edited logs too.

An entry starts as `reported`. It becomes `verified` when someone other than its author has repeated it. Checking the logs
does not prove which program chose the actions; repeating the run does.

## The older suite

`radiation-grid-v1` has 4 radiation profiles, 2 physics presets and 30 seeds, 240 episodes per controller in one table.
It keeps the older `flags_v1` diagnosis. See [Results](results.md).
