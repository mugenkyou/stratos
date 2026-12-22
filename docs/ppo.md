# PPO

```bash
python training/train_ppo.py configs/ppo_medium.yaml
python training/train_ppo.py --profile high --timesteps 500000 --seed 11 --save-path runs/models/mine
stratos compare ppo:runs/models/mine
```

There are configurations for `low`, `medium`, `high` and `storm`; options on the command line replace
their values. Training writes a `.contract.json` file next to the checkpoint with the observation,
action, reward and physics versions. `ppo:` needs it.

The network is a multilayer perceptron. There is no recurrent policy yet; it would need the
`sb3-contrib` package.

!!! warning "Not a strong baseline"
    The three policies in `models/ppo_obs_v1_high` (500,000 steps each) lose the spacecraft in every
    long storm, and only one of them beats `no_action` on the Hard track. They act often, and every action except `diagnose` uses battery charge that they cannot
    see. The [results](results.md) have the numbers.

Train on seeds below 1000. The benchmark uses seeds from 1000 up.
