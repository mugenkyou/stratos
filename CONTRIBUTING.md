# Contributing

> **Before you start:** the licence is all rights reserved, and there is no contribution agreement yet.
> Ask in an issue first, so that the terms for your work are clear before you write it.

## Set up

```bash
pip install -e ".[dev]"
cd visualization/frontend && npm ci && npm run build    # for the browser tests
```

## Check your change

```bash
ruff check . && mypy && pytest
mkdocs build    # needs the docs extra
```

## Rules

- Contracts, rewards and published benchmark suites have versions and never change. Add a new version.
- A change to the simulator that alters a result fails `test_engine_still_gives_the_reference_values`. Undo it, or
  publish a new suite version.
- A telemetry controller must never receive hidden state.
- Do not delete or weaken a test to make it pass.
- Report results with their interval, their seeds and the commit. Report failed episodes too.
- Never commit private weights, keys, or run output.
- If something can be a plugin, make it a plugin.

## Leaderboard entries

See [the benchmark page](docs/benchmark.md). A maintainer runs the check again before an entry becomes `verified`.
