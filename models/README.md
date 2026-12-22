# Checkpoints

| Path | Controller | Trained with |
|---|---|---|
| `ppo_obs_v1_high/seed{11,12,13}` | `ppo:PATH` | `training/train_ppo.py --profile high --timesteps 500000 --seed N` |
| `causal_v2/telemetry.json` | `causal_sensor:PATH` | `training/train_pure_causal.py --track telemetry --seed 11` |
| `causal_v2/privileged.json` | `causal:PATH` | `training/train_pure_causal.py --track privileged --seed 11` |
| `fdir_standard_seed42.zip` | `ppo_legacy:PATH` | historical |
| `causal/*.pkl` | `causal:PATH` | historical |

Historical files were trained with the state reset bug described in
[docs/history](../docs/history/README.md). `.zip` and `.pkl` files can run code when loaded.
