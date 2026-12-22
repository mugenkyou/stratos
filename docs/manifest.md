# Manifest reference

YAML or JSON. Unknown keys are errors.

{{ manifest }}

## Notes

- A `mission` fixes its own faults, starting state and length.
- `radiation` is a profile name, `none`, or a range such as `[0.1, 0.5]` together with `concurrent`.
- `concurrent: [1, 4]` starts one to four different faults within ten steps of each other.
- `controllers` accepts plain names as a short form of `{spec: NAME}`.
- Physics presets are `classic_v1` and `default_v1`, plus any that a plugin adds.
- The fingerprint of a manifest covers everything that can change a result, so not `name` or `runtime`.
- For the metrics, see [Metrics](metrics.md).
