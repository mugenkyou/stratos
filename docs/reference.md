# Reference

The commands and the manifest tables are generated from the code when the site is built (`mkdocs serve`).
`stratos --help` shows the same commands.

## Command line

Exit codes: 0 success, 1 a check failed, 2 the input was not valid, 3 the run did not finish. Results go to standard output and progress to standard error.

`run`, `compare` and `bench` also write their results as JSON into the run directory.

{{ commands }}

## Manifest

YAML or JSON. Unknown keys are errors.

{{ manifest }}

### Notes

- A `mission` fixes its own faults, starting state and length.
- `radiation` is a profile name, `none`, or a range such as `[0.1, 0.5]` together with `concurrent`.
- `concurrent: [1, 4]` starts one to four different faults within ten steps of each other.
- `controllers` accepts plain names as a short form of `{spec: NAME}`.
- Physics presets are `classic_v1` and `default_v1`, plus any that a plugin adds.
- The fingerprint of a manifest covers everything that can change a result, so not `name` or `runtime`.
- For the metrics, see [Metrics](research.md#metrics).

## Python API

Names in `import stratos as st` are public. Everything else may change between versions.

::: stratos.api.run
::: stratos.api.compare
::: stratos.api.load_run
::: stratos.api.results
::: stratos.api.table
::: stratos.controllers.base.Controller
::: stratos.controllers.base.register_controller
::: stratos.controllers.base.make_controller
::: stratos.environment.custom_faults.Fault
::: stratos.environment.custom_faults.register_fault
::: stratos.environment.state_model.register_preset
::: stratos.metrics.register_metric
::: stratos.rewards.register_reward
::: stratos.tasks.register_mission
::: stratos.envs.FaultRecoveryEnv
