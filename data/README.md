# Data

`telemetry_causal_rl.csv` is a historical training dataset: 100,000 steps with 41 columns. The simulator had a
[state reset error](../docs/history/README.md) when it was recorded, so do not train new policies on it.

To record a new dataset, run `python training/generate_telemetry_dataset.py`, or export a run with `stratos export`.
