# History

These files are kept as a record. Do not use their numbers as current results.

| File | Content |
|---|---|
| ARCHITECTURE.md, system-arch.md, component-diagram.mmd, QUICKSTART.md, CUSTOM_AGENTS.md | the early design |
| CHANGELOG_1000_STEPS.md, PARAMETER_COMPARISON.md | the physics change in commit `664f365` |
| RL_Training_and_Results.md, results/training_results.txt | the original causal curriculum |
| Earth_Satellite_RL_Simulation_Idea.md | the idea for the 3D view |
| deciding-when-to-look.md | how the diagnose action came about |
| [requirements.md](requirements.md), [engineering-report.md](engineering-report.md) | the plan and the work up to version 0.5.0 |

## Why the old results cannot be compared with new ones

- **State reset by two actions.** `load_shedding` and `thermal_throttle` built a new
  state from only four fields, which put memory, voltage and every other field back
  to nominal. Any policy that used them repaired unrelated faults for free. The
  results in this folder, in `models/` and in `data/telemetry_causal_rl.csv` were produced
  with that behaviour.
- **Hidden inputs.** The original policies read the true fault flags. Their results
  belong to the privileged track.
- **Survival says little.** Commit `664f365` slowed the battery drain. Since then a
  spacecraft that takes no action also survives 1,000 steps in the `low` to `storm`
  profiles, so "100% survival" is not evidence that a controller works.
- **Recovery was not measured.** The old recovery rate counted fault flags that were
  clear on the next step, and most flags last one step. The old dashboard moved the
  state back to nominal when a matching action was sent.

`models/` still holds the original checkpoints. They load with the `causal` and
`ppo_legacy` controllers on the privileged track.
