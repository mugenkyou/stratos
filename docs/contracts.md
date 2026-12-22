# Observations and actions

The layouts have version numbers. Changing a field or its order needs a new version, and a checkpoint
trained on another layout is refused, never padded or reordered.

## Observations

{{ observations }}

Telemetry has sensor noise that grows with radiation. The privileged layout has the true values.

## Actions: `action_v1`

{{ actions }}

An action is an ID or a command name. Anything else raises an error and leaves the episode unchanged.
The `reset` command restarts a subsystem; it does not restart the episode.
