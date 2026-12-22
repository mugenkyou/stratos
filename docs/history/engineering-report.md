# Engineering report

> **Kept as a record** of the work up to version 0.5.0, 22 December 2026. The licence has since changed to MIT, and
> documentation paths in this file may be old. Open work is listed in [Development](../development.md#open-work).

What was found, done and checked at each milestone.

## 0. One repository

- **Already there:** two diverged versions of the simulator, research code, interfaces, missions and the 3D page.
- **Done:** one engine, one set of contracts, a runner with paired statistics, rebuilt controllers, a dashboard that cannot change
  a stored run.
- **Found and fixed:** two actions reset unrelated state; checkpoints were padded or cut to fit; recovery counted actions, not
  repairs; a Linux import failed.
- **Checked:** 515 tests on Windows and on Linux in Docker. All 38 earlier commits are still in `main`.
- **Limits:** the new PPO policies are weak.

## 1. Public API and plugins

- **Reused:** the runner, the controller registry and Gymnasium's registration.
- **Done:** `import stratos as st`, two Gymnasium IDs, `register_*` for controllers, faults, presets, metrics, rewards and missions,
  entry points, an example package.
- **Checked:** `test_plugins.py`, Gymnasium's environment checker.

## 2. STRATOS-Bench 1.0 and the leaderboard

- **Done:** eleven frozen cells with a fingerprint, entries as YAML, checks that recompute and re-simulate.
- **Found:** a complete first run showed that diagnosis got *better* with noise and that a mission grade rewarded lost
  spacecraft. Both were fixed and the run was discarded. See [Decisions](../development.md#engineering-decisions).
- **Checked:** 10,300 episodes from a clean checkout of `3a94797`, no failures. All result files were recomputed from the logs.
  Five episodes per controller and track (550 in total) were simulated again and matched.

## 3. STRATOS Lab

- **Reused:** the runner as a separate process, the 3D page as a sandbox.
- **Done:** the page for configuring, comparing, replaying and exporting, its API, limits and a job queue.
- **Checked:** a test drives a real Chrome through the whole workflow and the error messages.
- **Limits:** one run at a time, one user, not hosted.

## 4. Quality, packaging and documentation

- **Done:** ruff, mypy, coverage, CI, this site with tables made from the code, governance and security files.
- **Found and fixed:** 131 type errors, a music file with unknown rights in the wheel, `stratos serve` ending in a
  traceback without its extra, build tools with known vulnerabilities, and a manifest setting that could send an API key to
  any server, and a Lab run that could hang for ever before it had written anything.
- **Checked:** see the table below.

| Check | Result |
|---|---|
| Tests on Windows, Python 3.13 | 631 passed |
| Tests on Linux in Docker, fresh clone of `e47b0ae`, Python 3.10 and 3.12 | 628 passed, 2 skipped (they need Chrome) on each |
| Same experiment on Windows (Python 3.13) and Linux (3.12) | `no_action`, `heuristic`, `diagnose_first` and `ppo_s11`, 3 seeds of 300 steps in high radiation: every logged value is equal, except decision times |
| Benchmark logs from Windows, played back on Linux | 10 Hard episodes for each of 6 controllers: no difference above 0.000001 |
| Docker image | builds from a clean clone; OpenEnv and the Lab answer |
| Coverage without the Streamlit panel | 89% |
| ruff, mypy | clean |
| Documentation examples | 19 tests pass, including a PPO run of 5,000 steps |
| Wheel in a new environment, outside the repository | installs, compares, registers the Gymnasium IDs |
| `npm audit` | no known vulnerabilities |
| `pip-audit` on the dependencies | one: Pillow 13.0.0, CVE-2026-137940, no fix available yet |

## Release readiness

| Version | Exit criterion in the plan | Ready? |
|---|---|---|
| v0.1 Usable | a stranger installs from PyPI and runs the README example | **No.** The code works from a clean install. The licence forbids use, and the package is not on PyPI. |
| v0.2 Comparable | two people on different machines get identical results | **Nearly.** Windows and Linux gave equal logs, but on one computer and not by two people. |
| v0.3 Public | the full workflow works in the hosted Lab | **No.** It works locally. Hosting, public docs and the licence are open. |
| v1.0 Community | an outside contributor and an outside maintainer | **No.** This needs a public project first. |

## Blocked on the owner

1. Written agreement of all authors to change the licence.
2. Accounts and approval for PyPI, the documentation site and a hosted Lab.
3. The source of `space.bg.mp3` and `earth_daymap.jpg`, or replacements.
4. A run of the Qwen3 agent, if it should appear on the leaderboard.
5. Private vulnerability reporting in the repository settings. `SECURITY.md` and the code of conduct rely on it, and
   outsiders can only use it when the repository is public.
6. A review of `GOVERNANCE.md`, `CODE_OF_CONDUCT.md` and `CONTRIBUTING.md`. They were drafted for the owner.
7. A public place for the benchmark logs. They only exist on one computer.

## Next

1. Make CI green on GitHub on all twelve combinations.
2. Improve the PPO recipe on training seeds, then decide on a recurrent policy.
3. For Bench 1.1: a stronger Holdout, and a cost for asking that a controller can feel.
