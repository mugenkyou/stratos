# Requirements

> **Kept as a record** of the work up to version 0.5.0, 22 December 2026. The licence has since changed to MIT, and
> documentation paths in this file may be old. Open work is listed in [Development](../development.md#open-work).

The tracker for the master plan. **Verified** means a test or a recorded run shows that it works. **Implemented**
means it exists but was not checked in the way the plan asks. **Partial**, **Missing** and **Blocked** mean what they say.

## Core

| Requirement | State | Where | Depends on | Open problems and next change | Accepted when, and how checked |
|---|---|---|---|---|---|
| One engine, two named presets | Verified | `environment/state_model.py` | | coefficients are not calibrated | both presets give their stored reference values; `test_benchmark.py` |
| Linux import and stray files | Verified | whole package | | | suite passes on Linux in Docker, Python 3.10 and 3.12; repeat for each release |
| Contracts `obs_v1`, `action_v1` | Verified | `contracts.py` | | | wrong checkpoints and actions are refused; `test_integration.py` |
| Gymnasium IDs, `check_env` | Verified | `envs.py` | contracts | | Gymnasium's own checker passes; `test_plugins.py` |
| OpenEnv on the same contract | Verified | `interface/`, `server/` | contracts | | same rewards as Gymnasium; `test_integration.py` |
| No hidden state in public data | Verified | `contracts.py`, `store.py` | | Gymnasium `info` has hidden state for research, as documented | leak tests in `test_integration.py`, `test_runner.py` |
| Diagnosis as a real decision, 0 to 40% noise | Verified | `environment/diagnostics.py`, `stratos_env.py` | | asking is cheap, see [Limitations](../limitations.md) | reports, corruption and accuracy; `test_diagnosis.py` |
| Rewards v1, v2, v3 | Verified | `rewards/` | | v3 severity term is always 0; kept, documented | bounds and values; `test_phase9_*`, `test_phase11_*` |
| Physics and faults documented | Verified | `docs/simulation.md`, `docs/faults.md` | | no external source for any number | tables come from the code; `test_docs.py` |

## Experiments

| Requirement | State | Where | Depends on | Open problems and next change | Accepted when, and how checked |
|---|---|---|---|---|---|
| Manifest and central runner | Verified | `runner/` | contracts | | `test_runner.py` |
| Same manifest, same result | Verified | `runner/` | | another operating system may round the last digits differently | equal logs for 1 and several workers; `test_runner.py` |
| Same result on two machines | Partial | `runner/` | CI | repeat it on a second computer | one experiment gave equal logs on Windows and on Linux in Docker, on one computer |
| Parquet store, audit split, checksums | Verified | `store.py` | | | `test_runner.py` |
| Recovery, safety and diagnosis metrics, intervals | Verified | `metrics.py` | store | model size and memory use are not measured | hand-made logs; `test_runner.py`, `test_benchmark.py` |
| Re-score and re-simulate logs | Verified | `leaderboard.py` | runner | cannot prove which program chose the actions | forged entries are found; `test_bench_cli.py` |
| STRATOS-Bench 1.0 | Verified | `bench.py` | runner, metrics | Hard is nearly solved by a rule; Holdout mostly fades by itself | complete run, no failures; [Results](../results.md) |
| Seeded leaderboard | Partial | `leaderboard/` | bench | 10 entries, none verified by others; logs are not hosted | entries follow from their logs |
| Command line | Verified | `cli.py` | runner | | `test_bench_cli.py`, `test_docs.py` |

## Controllers

| Requirement | State | Where | Depends on | Open problems and next change | Accepted when, and how checked |
|---|---|---|---|---|---|
| No-op, random, heuristic | Verified | `controllers/baselines.py` | | | benchmark run |
| PPO recipe, four profiles, 5,000-step smoke test | Verified | `training/`, `configs/` | `rl` extra | policies are weak: tune on seeds below 1000 | trains and evaluates; `test_docs.py` |
| Recurrent PPO | Missing | | `sb3-contrib` | decide after the plain recipe works | a recurrent checkpoint runs in the benchmark |
| Causal fit and policy | Verified | `causal/` | `causal` extra | learned graphs give fault flags no parents | fits and runs; `test_integration.py` |
| Language models: mock, timeout, retries | Verified | `controllers/llm.py` | `llm` extra | no hosted model has been run | mock model, failing server and slow server; `test_integration.py` |
| Qwen3-GRPO entry | Blocked | | private weights | the owner must run it and share the logs | an entry that follows from its logs |

## Lab, plugins and documentation

| Requirement | State | Where | Depends on | Open problems and next change | Accepted when, and how checked |
|---|---|---|---|---|---|
| Lab: configure, compare, watch, replay, export | Verified | `server/lab.py`, `visualization/frontend/src/lab/` | runner | | a real browser does all of it; `test_lab_ui.py` |
| Lab over the same runner | Verified | `server/lab.py` | runner | | `test_lab.py` |
| Hosted Lab | Blocked | | approval, accounts, user isolation | the Lab has no login, so hosting needs a design first | the reference workflow works on the hosted page |
| Plugins of every kind, entry points | Verified | `plugins.py`, `examples/` | | API may change before v1.0 | the example package loads; `test_plugins.py` |
| Documentation, six tutorials | Verified | `docs/` | | not published | examples run, strict build; `test_docs.py` |
| Colab tutorial | Partial | `notebooks/tutorial.ipynb` | public repository | not opened in Colab, because the repository is private | its code equals the tested tutorials; run it in Colab once |

## Quality, packaging and governance

| Requirement | State | Where | Depends on | Open problems and next change | Accepted when, and how checked |
|---|---|---|---|---|---|
| Lint, types, coverage of 85% | Verified | `pyproject.toml` | | the Streamlit panel (`stratos/ui`) is left out of both | ruff and mypy clean; 89% coverage |
| CI on three systems, Python 3.10 to 3.13 | Implemented | `.github/workflows/ci.yml` | GitHub Actions | tested by hand: Windows with 3.13, Linux with 3.10 and 3.12. macOS was never tested | all jobs are green on GitHub |
| Wheel and sdist, clean install | Verified | `pyproject.toml`, `MANIFEST.in` | | | installed and used outside the repository, core only |
| Published on PyPI | Blocked | | licence, the owner's account | reserve `stratos-fdir` | `pip install stratos-fdir` works |
| Release automation | Missing | | PyPI, docs hosting | add once the accounts exist | a tag publishes a release |
| Security review | Partial | `docs/security.md` | | no independent audit; Pillow has an advisory without a fix (CVE-2026-137940, indirect dependency) | the table in [Security](../../SECURITY.md) has tests |
| Governance files | Implemented | root, `.github/` | | branch protection is a repository setting, not changed here | an outside contributor uses them |
| Third-party notices | Partial | `THIRD_PARTY_NOTICES.md` | | music file and Earth texture have no recorded source | every shipped file has a source |
| Apache-2.0 licence | Blocked | `LICENSE` | written agreement of all authors | owner collects it | agreement on file, `LICENSE` replaced |
| External maintainer or contributor | Blocked | | public release | | one merged outside change |
