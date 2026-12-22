# STRATOS

STRATOS is a simulator and benchmark for spacecraft fault recovery. Radiation causes faults, a
controller sees noisy telemetry and picks one of eight actions, and STRATOS measures whether the
spacecraft really recovered.

It is a research simulator. Its coefficients were tuned by hand and it is not validated for flight
use; see [Limitations](limitations.md).

![The live simulator](images/simulator.png)

## Five minutes

```bash
pip install -e ".[lab]"
stratos compare heuristic diagnose_first --radiation high --episodes 5
```

This runs both controllers and `no_action` on the same faults, prints a table with 95% intervals and
stores everything in `runs/`. The same in Python:

```python
import stratos as st

run = st.compare(["heuristic", "diagnose_first"], radiation="high", episodes=5, max_steps=300)
print(st.table(run))
```

To do it in a browser, build the pages once and start the server, then open <http://localhost:8000/lab.html>:

```bash
cd visualization/frontend && npm ci && npm run build && cd ../..    # once; needs Node.js 20.19, or 22.12 or later
stratos serve
```

## Where to go next

- [Tutorials](tutorials.md): a simulation, your own controller, your own fault, a paired
  comparison, PPO and a dataset export.
- [STRATOS-Bench](benchmark.md): the fixed benchmark and how to submit a result.
- [Plugins](plugins.md): add controllers, faults, metrics, rewards, presets and missions.
