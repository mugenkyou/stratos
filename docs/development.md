# Development

## Repository structure

```text
stratos/          the Python package
tests/            the test suite; test_phase*.py cover the engine, the others are named by topic
examples/         a controller in one file, and a complete plugin package
notebooks/        the tutorial for Colab, and the record of a language-model training run
training/         training and dataset scripts
configs/          settings for the training scripts
models/           trained checkpoints; models/README.md says how each one was made
data/             the historical training dataset
benchmarks/       published benchmark numbers
leaderboard/      one file per benchmark entry
visualization/    source of the browser pages (TypeScript, three.js)
docs/             these pages; docs/history has old records
```

`runs/`, `site/` and `stratos/server/static/` are generated and not in Git. `openenv.yaml` and `.streamlit/` stay in the
root because their tools look for them there. `inference.py`, which runs the three missions with a language model, is also
started from the root.

## Development setup

```bash
pip install -e ".[dev,docs]"
cd visualization/frontend && npm ci && npm run build    # for the browser tests
```

While you work on the pages, start `stratos serve` and run `npm run dev` in `visualization/frontend`.

## Testing

```bash
ruff check . && mypy && pytest
pytest tests/test_runner.py    # one topic
```

The browser tests need Chrome and the built pages; without them they are skipped. `test_docs.py` runs the examples on
these pages. `docs/hooks.py` fills the markers in double braces
with tables made from the code when the site is built.

## Building

```bash
python -m build            # wheel and source package in dist/; build the browser pages first
mkdocs build               # this site, in site/
docker build -t stratos .  # OpenEnv server and Lab
```

## Continuous integration

`.github/workflows/ci.yml` runs on pull requests and on `main`. It builds the browser pages, checks style and types, runs
the tests on Linux, macOS and Windows with Python 3.10 to 3.13, needs 85% coverage, installs the wheel in a clean
environment and builds this site.

## Release process

Releases are made by hand; nothing is published automatically, and nothing is on PyPI yet.

1. Change `__version__` in `stratos/__init__.py` and `version` in `CITATION.cff`.
2. Merge to `main` and wait until every check passes.
3. Tag the commit, for example `v0.5.0`.
4. Take the packages from the `dist` artifact of that run. They contain the browser pages.

The package, the contracts (`obs_v1`, `action_v1`), the rewards and the benchmark (`stratos-bench-1.0`) have separate
versions. A published contract, reward or benchmark is never changed.

## Architecture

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

### One step

1. Scheduled or random faults change the true state.
2. The action is applied. An invalid action raises an error before anything changes.
3. The physics advance.
4. Fault flags and mission limits are checked.
5. The sensors produce noisy telemetry.

Random numbers come from separate streams for physics, faults, sensors, diagnosis and the starting
state, all derived from the episode seed. A controller therefore cannot change which faults it meets.

### What a controller may know

A telemetry controller receives the public observation, the step number and its own diagnosis
replies. It never receives the reward, because the reward is computed from hidden state. Controllers
that read hidden state are on the *privileged* track and are always listed separately.

## Engineering decisions

Choices that shape the project, and the places where it differs from the master plan.

| # | Decision | Reason |
|---|---|---|
| 1 | One repository holds the simulator, the interfaces, the Lab and the benchmark. | One place to install, test and cite. |
| 2 | One engine with two named presets, `classic_v1` and `default_v1`. | Earlier versions used different memory coefficients. The preset is recorded with every run, so the difficulty never changes silently. |
| 3 | The package stays in `stratos/`, not `src/stratos/`. | Moving every file would change much and fix nothing. A clean-install check covers what `src/` protects against. |
| 4 | Controllers use `act(obs, info)` and `self.read(obs)`, not `act(obs, history)`. | The observation stays the plain array that Gymnasium uses. |
| 5 | Presets are registered in Python or set in a manifest, not in separate YAML files. | One mechanism fewer. |
| 6 | Faults are drawn before the episode from a fixed reference state. | A controller cannot change which faults it meets, so comparisons are paired. |
| 7 | Recovery is measured from the state, never from the action taken. | The old counters gave credit for sending a matching action. |
| 8 | The reward is not shown to controllers. | It is computed from hidden state and would leak it. |
| 9 | The Medium track is the original thermal mission. Hard has 300 steps and 100 seeds. | The plan fixed neither number. |
| 10 | Every benchmark run includes `no_action` as well as `heuristic`. | Some faults fade without help. |
| 11 | `faults.parquet` is an extra file next to the audit log. | One row per fault is easier to check than flags per step. |
| 12 | The Lab has no login and listens on this computer only. | It is a tool for one user. Hosting it needs a different design. |
| 13 | Each Lab run is a separate process that runs `stratos run`. | It can be stopped, and it cannot take the server down. |
| 14 | No recurrent PPO. | It needs another dependency, and the plain PPO recipe has to work first. |

### Changes made before STRATOS-Bench 1.0 was published

A first complete run showed two flaws in the benchmark and one in a baseline. That run was discarded and is not reported.

- **Diagnosis.** A report only named a fault while its flag was up, usually for one step. A correct report then said
  `none` while the damage remained, and controllers did *better* with more noise. `damage_v2` names the faults whose
  damage is still there. Older runs and `radiation-grid-v1` keep `flags_v1`.
- **Mission grade.** A random controller scored 0.98 on the easy mission while losing the spacecraft in most
  episodes. `mission_score` is 0 for a lost spacecraft and now ranks those tracks. The old grade is still shown.
- **`diagnose_first`.** The rule only did half of the repair for an upset. It now resets and then scrubs. It was
  corrected after looking at trial runs on benchmark seeds, so read its score as a reference, not as a held-out result.

## Open work

- Run the benchmark on a second computer, and host its logs.
- Improve the PPO recipe on training seeds, then decide on a recurrent policy.
- For a next benchmark version: harder held-out faults, and a cost for asking that a controller can feel.
- Publish the package and this site.
- See the first complete CI run pass on GitHub. macOS has not been tested in any other way.
- Turn on private vulnerability reporting in the repository settings; `SECURITY.md` relies on it.
- Replace the background music. See `THIRD_PARTY_NOTICES.md`.
