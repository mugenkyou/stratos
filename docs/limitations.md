# Limitations

**The simulator**

- Values are normalised and were tuned by hand. Nothing is calibrated against flight data, and results say
  nothing about a real spacecraft.
- There are two batteries and two computer temperatures, left from different project phases. The ones that end a
  mission have no sensor and `battery_level` never recharges, so a telemetry controller cannot see how close it is
  to losing the spacecraft.
- `power_temperature` reaches its maximum in long episodes and stays there.
- No action repairs a power fault faster than waiting.

**The benchmark**

- The benchmark is new and has only been run by its authors. See [Results](results.md).
- A simple rule, `diagnose_first`, nearly solves the Hard track. The track separates weak controllers, not strong
  ones.
- Diagnosis noise has little effect on a controller that can ask again. The noise tracks mostly show whether a
  controller trusts a single report too much.
- Most Holdout faults fade without help. The track finds controllers that do harm rather than ones that generalise.
- The historical mission graders read little more than the final memory state. `mission_score` is 0 for a lost
  spacecraft for that reason.

**The controllers**

- The published benchmark contains feedforward PPO policies. The separate [paper protocol](paper.md) adds an LSTM trainer.
- The public STRATOS-Bench release excludes the private Qwen3 weights. The paper protocol can train new adapters.

**The software**

- `episode_timeout_s` cannot interrupt a controller that never returns.
- The Lab runs one experiment at a time and has no user accounts.
