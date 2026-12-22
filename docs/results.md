# Results

## STRATOS-Bench 1.0

Ten controllers, 10,300 episodes, run from commit `3a94797` on one Windows computer. No episode failed. Every number,
with its interval, is in
[stratos-bench-1.0.json](https://github.com/mugenkyou/stratos/blob/main/benchmarks/results/stratos-bench-1.0.json).

### Overview

Recovery rate, or the mission score for *Medium* and *Mission easy*. A percentage in brackets is the survival rate
where it is below 100%.

**Telemetry track**

| Controller | Easy | Hard | Storm | Holdout | Mission hard | Medium | Mission easy |
|---|---|---|---|---|---|---|---|
| diagnose_first | 1.000 | 0.947 | 0.717 (20%) | 0.912 | 0.785 | 0.255 | 0.900 |
| ppo_s11 | 0.429 | 0.382 | 0.153 (0%) | 0.792 | 0.128 | 0.288 | 0.870 |
| heuristic | 0.228 | 0.359 | 0.477 | 0.918 | 0.163 | 0.897 | 0.870 |
| no_action | 0.228 | 0.282 | 0.311 | 0.933 | 0.304 | 0.255 | 0.870 |
| ppo_s12 | 0.143 | 0.266 | 0.077 (0%) | 0.762 | 0.083 | 0.299 | 0.870 |
| ppo_s13 | 0.172 | 0.261 | 0.042 (0%) | 0.787 | 0.279 | 0.255 | 0.870 |
| causal_sensor | 0.228 (90%) | 0.156 (0%) | 0.161 (0%) | 0.587 (0%) | 0.000 (0%) | 0.018 (2%) | 0.870 |
| random | 0.124 (0%) | 0.125 (0%) | 0.016 (0%) | 0.090 (0%) | 0.046 (0%) | 0.000 (0%) | 0.198 (20%) |

**Privileged track**

| Controller | Easy | Hard | Storm | Holdout | Mission hard | Medium | Mission easy |
|---|---|---|---|---|---|---|---|
| rule_privileged | 0.625 | 0.603 (99%) | 0.197 (0%) | 0.612 (98%) | 0.232 (8%) | 0.898 | 0.870 |
| causal_v2 | 0.254 | 0.280 | 0.281 (0%) | 0.891 | 0.450 (99%) | 0.269 | 0.870 |

### What the numbers say

- `diagnose_first` is far ahead on Hard and nearly solves it. It is a short rule: diagnose every few steps, then
  apply the matching repair. It was corrected after trial runs on these seeds, so it is a reference and not a held-out
  result.
- In a long Storm the same rule repairs the most faults but loses the spacecraft in 80% of episodes. Its many actions
  drain a battery that has no sensor. `heuristic` acts less and always survives.
- **PPO is not a strong baseline.** On Hard, one training seed of three beats `no_action`; the other two cannot be told
  apart from it. In Storm all three lose the spacecraft every time.
- On Holdout nothing beats waiting. Those faults mostly fade without help.
- `causal_sensor` loses the spacecraft in every Hard, Storm and Holdout episode.
- `random` has a historical grade of 0.984 on the easy mission while it survives 20% of episodes. That is why the
  tracks are ranked by `mission_score`.

### Diagnosis noise

`diagnose_first` on the Hard faults:

| Noise | Recovery | Steps to recovery | Diagnoses | Of those, not needed | Correct reports |
|---|---|---|---|---|---|
| 0% | 0.953 [0.912, 0.984] | 5.3 [4.0, 7.5] | 52.3 | 47.4 | 0.997 |
| 10% | 0.952 [0.912, 0.985] | 5.8 [4.4, 8.1] | 51.0 | 46.1 | 0.912 |
| 20% | 0.947 [0.904, 0.981] | 7.3 [4.6, 12.2] | 50.3 | 45.2 | 0.827 |
| 30% | 0.949 [0.907, 0.982] | 7.2 [5.8, 8.9] | 49.5 | 44.3 | 0.754 |
| 40% | 0.953 [0.912, 0.984] | 6.8 [5.8, 8.0] | 48.7 | 44.0 | 0.672 |

Noise makes single reports wrong but hardly changes recovery, because this controller can ask again and spends little
to do so. The tracks do not measure how costly a wrong diagnosis is for a controller that asks rarely.
Controllers that never diagnose have the same result at every noise level.

### Hard

**Telemetry track**

| Controller | Episodes | Recovery | Steps to recovery | Survival | Min battery | Unsafe actions | Latency ms | Recovery vs no_action |
|---|---|---|---|---|---|---|---|---|
| diagnose_first | 100 | 0.947 [0.904, 0.981] | 7.3 [4.6, 12.2] | 1.000 [1.000, 1.000] | 0.583 [0.559, 0.607] | 0.0048 [0.0040, 0.0056] | 0.040 [0.039, 0.041] | +0.665 [+0.585, +0.742] |
| ppo_s11 | 100 | 0.382 [0.296, 0.471] | 6.9 [5.1, 8.8] | 1.000 [1.000, 1.000] | 0.510 [0.493, 0.527] | 0.0001 [0.0000, 0.0003] | 0.837 [0.826, 0.848] | +0.108 [+0.021, +0.195] |
| heuristic | 100 | 0.359 [0.281, 0.439] | 18.2 [6.3, 33.9] | 1.000 [1.000, 1.000] | 0.658 [0.636, 0.681] | 0.0000 [0.0000, 0.0000] | 0.018 [0.017, 0.018] | +0.077 [+0.035, +0.126] |
| no_action | 100 | 0.282 [0.207, 0.361] | 4.0 [2.9, 5.2] | 1.000 [1.000, 1.000] | 0.663 [0.640, 0.686] | 0.0000 [0.0000, 0.0000] | 0.003 [0.003, 0.003] | reference |
| ppo_s12 | 100 | 0.266 [0.194, 0.343] | 5.3 [3.9, 7.0] | 1.000 [1.000, 1.000] | 0.487 [0.473, 0.501] | 0.0000 [0.0000, 0.0000] | 0.887 [0.871, 0.903] | -0.013 [-0.060, +0.031] |
| ppo_s13 | 100 | 0.261 [0.191, 0.336] | 6.3 [4.4, 8.8] | 1.000 [1.000, 1.000] | 0.483 [0.467, 0.500] | 0.0000 [0.0000, 0.0000] | 0.828 [0.816, 0.840] | -0.019 [-0.064, +0.025] |
| causal_sensor | 100 | 0.156 [0.101, 0.216] | 3.2 [2.3, 4.3] | 0.000 [0.000, 0.000] | 0.696 [0.673, 0.719] | 0.0326 [0.0298, 0.0354] | 0.862 [0.789, 0.939] | -0.117 [-0.180, -0.059] |
| random | 100 | 0.125 [0.066, 0.188] | 4.6 [3.3, 6.0] | 0.000 [0.000, 0.000] | 0.283 [0.248, 0.317] | 0.2604 [0.2421, 0.2788] | 0.021 [0.020, 0.022] | -0.153 [-0.261, -0.046] |

**Privileged track**

| Controller | Episodes | Recovery | Steps to recovery | Survival | Min battery | Unsafe actions | Latency ms | Recovery vs no_action |
|---|---|---|---|---|---|---|---|---|
| rule_privileged | 100 | 0.603 [0.528, 0.675] | 3.4 [2.6, 4.4] | 0.990 [0.970, 1.000] | 0.560 [0.531, 0.588] | 0.0003 [0.0001, 0.0005] | 0.045 [0.044, 0.046] | +0.306 [+0.202, +0.410] |
| causal_v2 | 100 | 0.280 [0.204, 0.359] | 4.2 [3.0, 5.5] | 1.000 [1.000, 1.000] | 0.636 [0.614, 0.658] | 0.0000 [0.0000, 0.0001] | 0.054 [0.051, 0.058] | -0.002 [-0.017, +0.016] |

### Storm

**Telemetry track**

| Controller | Episodes | Recovery | Steps to recovery | Survival | Min battery | Unsafe actions | Latency ms | Recovery vs no_action |
|---|---|---|---|---|---|---|---|---|
| diagnose_first | 30 | 0.717 [0.671, 0.762] | 24.7 [19.1, 30.8] | 0.200 [0.067, 0.333] | 0.117 [0.106, 0.131] | 0.0013 [0.0009, 0.0017] | 0.042 [0.041, 0.044] | +0.406 [+0.359, +0.452] |
| heuristic | 30 | 0.477 [0.446, 0.508] | 103.8 [83.3, 126.4] | 1.000 [1.000, 1.000] | 0.400 [0.387, 0.413] | 0.0000 [0.0000, 0.0000] | 0.017 [0.016, 0.017] | +0.165 [+0.137, +0.196] |
| no_action | 30 | 0.311 [0.281, 0.341] | 9.9 [7.4, 12.9] | 1.000 [1.000, 1.000] | 0.405 [0.392, 0.418] | 0.0000 [0.0000, 0.0000] | 0.003 [0.003, 0.003] | reference |
| causal_sensor | 30 | 0.161 [0.132, 0.192] | 8.0 [5.0, 11.6] | 0.000 [0.000, 0.000] | 0.597 [0.565, 0.629] | 0.0040 [0.0036, 0.0045] | 0.176 [0.165, 0.188] | -0.150 [-0.176, -0.126] |
| ppo_s11 | 30 | 0.153 [0.131, 0.175] | 14.8 [11.4, 18.7] | 0.000 [0.000, 0.000] | 0.208 [0.205, 0.212] | 0.0000 [0.0000, 0.0000] | 1.129 [1.074, 1.188] | -0.158 [-0.183, -0.133] |
| ppo_s12 | 30 | 0.077 [0.061, 0.095] | 18.1 [13.5, 23.4] | 0.000 [0.000, 0.000] | 0.205 [0.200, 0.209] | 0.0000 [0.0000, 0.0000] | 0.896 [0.879, 0.918] | -0.234 [-0.258, -0.210] |
| ppo_s13 | 30 | 0.042 [0.028, 0.057] | 19.4 [12.6, 27.1] | 0.000 [0.000, 0.000] | 0.201 [0.197, 0.205] | 0.0000 [0.0000, 0.0000] | 0.853 [0.839, 0.867] | -0.269 [-0.294, -0.245] |
| random | 30 | 0.016 [0.008, 0.025] | 6.0 [3.5, 8.9] | 0.000 [0.000, 0.000] | 0.439 [0.376, 0.498] | 0.2458 [0.2074, 0.2896] | 0.021 [0.020, 0.021] | -0.295 [-0.324, -0.265] |

**Privileged track**

| Controller | Episodes | Recovery | Steps to recovery | Survival | Min battery | Unsafe actions | Latency ms | Recovery vs no_action |
|---|---|---|---|---|---|---|---|---|
| causal_v2 | 30 | 0.281 [0.240, 0.323] | 44.2 [30.3, 61.3] | 0.000 [0.000, 0.000] | 0.091 [0.085, 0.096] | 0.0009 [0.0005, 0.0014] | 0.200 [0.188, 0.213] | -0.030 [-0.088, +0.028] |
| rule_privileged | 30 | 0.197 [0.166, 0.228] | 25.4 [18.0, 33.9] | 0.000 [0.000, 0.000] | 0.075 [0.060, 0.096] | 0.0053 [0.0038, 0.0079] | 0.047 [0.045, 0.048] | -0.115 [-0.168, -0.061] |

### Holdout

**Telemetry track**

| Controller | Episodes | Recovery | Steps to recovery | Survival | Min battery | Unsafe actions | Latency ms | Recovery vs no_action |
|---|---|---|---|---|---|---|---|---|
| no_action | 100 | 0.933 [0.873, 0.978] | 5.9 [3.6, 9.8] | 1.000 [1.000, 1.000] | 0.631 [0.610, 0.653] | 0.0000 [0.0000, 0.0000] | 0.003 [0.003, 0.003] | reference |
| heuristic | 100 | 0.918 [0.851, 0.970] | 6.0 [3.7, 9.9] | 1.000 [1.000, 1.000] | 0.627 [0.605, 0.649] | 0.0000 [0.0000, 0.0000] | 0.017 [0.016, 0.017] | -0.015 [-0.045, +0.000] |
| diagnose_first | 100 | 0.912 [0.846, 0.971] | 3.7 [3.0, 4.6] | 1.000 [1.000, 1.000] | 0.564 [0.540, 0.588] | 0.0049 [0.0042, 0.0057] | 0.041 [0.040, 0.042] | -0.023 [-0.061, +0.000] |
| ppo_s11 | 100 | 0.792 [0.692, 0.877] | 8.8 [6.6, 11.4] | 1.000 [1.000, 1.000] | 0.492 [0.476, 0.508] | 0.0000 [0.0000, 0.0000] | 1.071 [1.040, 1.104] | -0.158 [-0.250, -0.083] |
| ppo_s13 | 100 | 0.787 [0.691, 0.875] | 7.0 [5.5, 8.7] | 1.000 [1.000, 1.000] | 0.484 [0.467, 0.501] | 0.0000 [0.0000, 0.0000] | 0.895 [0.884, 0.906] | -0.172 [-0.262, -0.090] |
| ppo_s12 | 100 | 0.762 [0.659, 0.857] | 7.6 [5.8, 9.5] | 1.000 [1.000, 1.000] | 0.477 [0.463, 0.492] | 0.0000 [0.0000, 0.0000] | 0.906 [0.892, 0.922] | -0.190 [-0.293, -0.103] |
| causal_sensor | 100 | 0.587 [0.473, 0.693] | 4.3 [3.4, 5.5] | 0.000 [0.000, 0.000] | 0.662 [0.641, 0.683] | 0.0309 [0.0282, 0.0336] | 0.901 [0.824, 0.983] | -0.295 [-0.409, -0.189] |
| random | 100 | 0.090 [0.037, 0.149] | 2.1 [1.4, 2.9] | 0.000 [0.000, 0.000] | 0.256 [0.226, 0.287] | 0.2638 [0.2456, 0.2824] | 0.021 [0.021, 0.022] | -0.831 [-0.915, -0.738] |

**Privileged track**

| Controller | Episodes | Recovery | Steps to recovery | Survival | Min battery | Unsafe actions | Latency ms | Recovery vs no_action |
|---|---|---|---|---|---|---|---|---|
| causal_v2 | 100 | 0.891 [0.819, 0.949] | 6.0 [3.7, 9.9] | 1.000 [1.000, 1.000] | 0.607 [0.588, 0.626] | 0.0002 [0.0001, 0.0004] | 0.054 [0.051, 0.057] | -0.037 [-0.097, +0.015] |
| rule_privileged | 100 | 0.612 [0.528, 0.697] | 6.9 [5.7, 8.2] | 0.980 [0.950, 1.000] | 0.488 [0.464, 0.512] | 0.0014 [0.0003, 0.0035] | 0.056 [0.051, 0.062] | -0.351 [-0.448, -0.254] |

### How far to trust this

- The authors ran it. Nobody outside the project has repeated it, so every entry is `reported`.
- The logs (steps, hidden truth, faults) are not hosted yet. The entries contain their checksums.
- The first complete run was discarded because of flaws in the benchmark; see
  [Decisions](development.md#engineering-decisions).
- Decision times were measured with eight episodes in parallel.
- Not run: the Qwen3 agent, whose weights are private, and any hosted language model.

## Older suite: radiation-grid-v1

This suite uses the older `flags_v1` diagnosis. Mean over 240 episodes with a 95% interval. Run from commit `f5995b5`; every number is in
[benchmarks/results/radiation-grid-v1.json](https://github.com/mugenkyou/stratos/blob/main/benchmarks/results/radiation-grid-v1.json).

### Telemetry track

| Controller | Recovery | Recovery vs no_action | Survival | Min battery | Unsafe actions |
|---|---|---|---|---|---|
| heuristic | 0.375 [0.333, 0.418] | +0.090 [+0.073, +0.109] | 1.000 [1.000, 1.000] | 0.456 [0.451, 0.461] | 0.0000 [0.0000, 0.0000] |
| no_action | 0.285 [0.236, 0.332] | reference | 1.000 [1.000, 1.000] | 0.466 [0.461, 0.471] | 0.0000 [0.0000, 0.0000] |
| heuristic_v1 | 0.179 [0.138, 0.223] | -0.106 [-0.151, -0.066] | 0.212 [0.087, 0.350] | 0.435 [0.409, 0.464] | 0.0049 [0.0038, 0.0063] |
| causal_sensor | 0.171 [0.133, 0.210] | -0.114 [-0.134, -0.095] | 0.242 [0.179, 0.308] | 0.574 [0.556, 0.592] | 0.0034 [0.0030, 0.0037] |
| ppo_s11 | 0.160 [0.122, 0.202] | -0.124 [-0.165, -0.086] | 0.000 [0.000, 0.000] | 0.217 [0.215, 0.218] | 0.0000 [0.0000, 0.0000] |
| ppo_s12 | 0.076 [0.052, 0.103] | -0.208 [-0.252, -0.166] | 0.000 [0.000, 0.000] | 0.214 [0.212, 0.216] | 0.0000 [0.0000, 0.0000] |
| ppo_s13 | 0.045 [0.027, 0.067] | -0.239 [-0.284, -0.195] | 0.000 [0.000, 0.000] | 0.210 [0.206, 0.212] | 0.0000 [0.0000, 0.0000] |
| random | 0.015 [0.005, 0.028] | -0.269 [-0.315, -0.224] | 0.000 [0.000, 0.000] | 0.441 [0.379, 0.501] | 0.2668 [0.2318, 0.3067] |

### Privileged track

| Controller | Recovery | Recovery vs no_action | Survival | Min battery | Unsafe actions |
|---|---|---|---|---|---|
| rule_privileged | 0.354 [0.315, 0.395] | +0.059 [+0.002, +0.118] | 0.138 [0.083, 0.196] | 0.118 [0.105, 0.132] | 0.0024 [0.0018, 0.0031] |
| causal_v2 | 0.294 [0.242, 0.350] | +0.015 [-0.033, +0.064] | 0.517 [0.475, 0.567] | 0.232 [0.215, 0.249] | 0.0005 [0.0003, 0.0006] |
| causal_historical | 0.274 [0.225, 0.323] | -0.011 [-0.022, -0.000] | 0.738 [0.713, 0.762] | 0.287 [0.273, 0.300] | 0.0000 [0.0000, 0.0000] |
| ppo_historical | 0.261 [0.210, 0.313] | -0.023 [-0.036, -0.011] | 0.821 [0.787, 0.850] | 0.369 [0.357, 0.380] | 0.0000 [0.0000, 0.0000] |

`ppo_s11` to `ppo_s13` are three training seeds of the same recipe (500,000 steps, `high`
radiation). `causal_sensor` and `causal_v2` were trained with this version. The `_historical`
controllers are the original STRATOS checkpoints.

### What the numbers say

- `heuristic` is the only telemetry controller that beats taking no action. It scrubs memory
  when memory drops and otherwise waits.
- **The new PPO policies are worse than doing nothing.** They lose the spacecraft in every
  episode. The recipe needs work before PPO is a useful baseline here.
- Every action except `diagnose` uses charge from `battery_level`, which has no sensor and never recharges.
  Below about 47% the hidden temperature starts to climb, and the mission is lost. Controllers
  that act often fail this way without any warning in their telemetry.
- `causal_v2` cannot be told apart from `no_action` on recovery (the interval includes 0).
  `rule_privileged` recovers slightly more faults but usually loses the spacecraft.
- Most faults in `no_action` episodes either do no lasting damage or fade, so always compare
  against it.

Not run: the Qwen3 agent. Its weights are private and were not available for this benchmark.
Decision times were measured with 8 episodes running in parallel.
