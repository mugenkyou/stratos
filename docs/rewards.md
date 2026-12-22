# Reward functions

Rewards are for training. No recovery metric depends on them, and the runner never shows them to a
controller, because they are computed from hidden state.

| Version | Per step | When the spacecraft is lost |
|---|---|---|
| `v1` | 1 - action cost | -50 |
| `v2` (default) | 1.5 uptime - 1.0 fault severity - 0.1 energy - 0.5 recovery latency - 0.05 action cost | -30 |
| `v3` | v2 with recovery latency at 2.0, and penalties for harmful and unnecessary actions | -30 |

The terms of `v2` and `v3` lie between 0 and 1 before weighting. *Uptime* is 1 when no fault flag is up.
*Recovery latency* is the distance of two temperatures and the battery from their nominal values.

Running out of steps is not a failure and has no penalty. The definitions never change; a correction
gets a new version. `v3` has a known defect: its severity term looks for a field with the wrong name
and is always 0.

Each component is in the public log as `reward_*`. To add a reward, use `st.register_reward`.
