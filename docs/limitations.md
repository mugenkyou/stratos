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

- The PPO policies are weak, there is no recurrent policy, and the learned causal graphs explain little.
- The Qwen3 agent has not been benchmarked: its weights are private.

**The software**

- `episode_timeout_s` cannot interrupt a controller that never returns.
- The Lab runs one experiment at a time and has no user accounts.
- The licence does not allow use without written permission yet.
