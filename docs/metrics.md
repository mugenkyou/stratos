# Metrics

Metrics are computed from the logs only, so anyone can repeat them.

{{ metrics }}

## Statistics

Each metric is computed per episode, then averaged. Intervals are 95% bootstrap intervals over seeds.
Differences are taken seed by seed against the reference controller, then averaged. An episode without
damage has no recovery rate and is left out of that metric; `n` shows how many episodes remain.

An episode that ended in an error counts as not survived.

## Reading a recovery rate

Some faults fade without help, so always compare with `no_action` on the same seeds. Taking an action earns
nothing by itself. Read recovery next to survival: a controller can repair many faults and still lose the
spacecraft.
