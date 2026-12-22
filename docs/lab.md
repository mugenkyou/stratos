# STRATOS Lab

```bash
stratos serve
stratos serve --controller heuristic --controller mine=ppo:runs/models/mine
```

Open <http://localhost:8000/lab.html>. In a source checkout, [build the pages](installation.md#browser-pages) first.

![Results and telemetry of two strategies](images/lab.png)

1. **Configure.** Choose the physics, the starting state, the faults or a benchmark track, the diagnosis
   noise, the seeds and two strategies.
2. **Run both.** The page shows progress. You can open episodes that both strategies have finished while the
   others still run, or cancel; finished episodes are kept.
3. **Compare.** The table shows each metric with its interval, and the difference paired by seed.
4. **Replay.** Pick an episode and move through it. The charts share one step marker. The cards show the
   action, the reason, the diagnosis and the reward terms. *Show hidden truth* adds the faults, their outcome
   and the variables without a sensor.
5. **Export.** Download the settings, the results and the logs. `stratos run manifest.json` repeats the run.

A run started from a benchmark track uses that track's scenario with your seeds. It is an experiment, not an
official benchmark result. Those come from `stratos bench` only.

The **live sandbox** at `/` shows one spacecraft in 3D and lets you inject faults while it runs. Its results are
not stored.

## Limits

One run at a time, up to four waiting. A run may have 200 episodes, 5,000 steps per episode, 500,000 steps in
total and 30 minutes. Use the command line for more.

Browsers choose controllers from the list you start the server with. They cannot send code or file paths. There
is no login, so the server listens on this computer only; see [Security](security.md). `--read-only` serves stored
runs and starts nothing.

## API

| Request | Does |
|---|---|
| `GET /api/options` | everything the form offers, and the limits |
| `POST /api/runs` | start an experiment; returns `run_id` |
| `GET /api/runs`, `GET /api/runs/ID` | stored runs; settings and results of one |
| `GET /api/runs/ID/status`, `/events` | progress once, or as server-sent events |
| `POST /api/runs/ID/cancel` | stop it |
| `GET /api/runs/ID/episode?controller=&seed=&audit=` | one episode as columns |
| `GET /api/runs/ID/files/NAME` | download a file |
