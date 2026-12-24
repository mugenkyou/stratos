# STRATOS paper protocol

This module implements the experiment described in *STRATOS: Autonomous Spacecraft Fault Diagnosis and Recovery via Qwen3, LoRA and Group Relative Policy Optimization*. It shares the simulator's physical equations, fault effects, telemetry contract, diagnostic model and action processors. Its episode loop, terminal conditions, reward, learners and statistics are isolated under `stratos/paper/` so the [existing benchmark](results.md) remains comparable with earlier releases.

## Run a local baseline

From the checkout, install the package and choose a fresh output directory. The three rule-based methods need only the core installation.

```bash
python -m pip install -e .
stratos paper evaluate --method heuristic --episodes 10 --seeds 42 --out runs/paper-demo
```

Use `noop`, `random` or `heuristic` for individual controls. Omit the episode and seed overrides to run 500 episodes for each of 42, 43 and 44. The heuristic calls diagnose, then looks up the top reported class. Its only input is public telemetry and the prior probe response.

## Train and compare

The research code expects its own seed-specific checkpoints. The historical single-adapter notebook and the public 256-unit benchmark PPO weights are incompatible. No private adapters ship here. The following commands are for a CUDA machine with suitable PyTorch and bitsandbytes support. They download the base checkpoint on first use. For CPU development with a local small Qwen3 backbone, use `--device cpu --precision fp32 --backbone PATH` and install the `paper` extra. Use the same backbone at evaluation.

```bash
python -m pip install -e '.[paper-cuda]'
for method in mlp-ppo lstm-ppo qwen-ppo qwen-grpo; do
    stratos paper train --method "$method" --device cuda --out runs/paper-models
done
stratos paper evaluate --device cuda --precision fp16 --out runs/main
```

The default comparison requires all four trained policies. Missing checkpoints produce an error. Each checkpoint stores the trainable state and run options. Training writes a JSONL record per prompt and update. The first sampled command advances the trajectory. Other GRPO candidates run on independent deep copies including all RNG states. The trainer records actual step counts. One epoch of 500 prompts with G=4 gives 2,000 interactions and 125 updates per seed. PPO takes one step per prompt and four optimizer passes per rollout. The prompt budgets match, the interaction counts differ. To change the PPO interaction budget set `--prompts 2000`.

## Study and figures

```bash
for variant in safety recovery cost; do
    stratos paper train --method qwen-grpo --device cuda --variant "$variant" --out "runs/paper-models/$variant"
done
stratos paper study --device cuda --precision fp16 --out runs/study
python -m stratos.paper.report runs/main --study runs/study
```

The study evaluates both Qwen policies at 0%, 10%, 20%, 30% and 40% corruption. It separately masks diagnosis and removes history at inference. Weight variants require retraining. Each increases one coefficient by 25% for severity, latency or cost. For independent ablation training use `--no-diagnosis` or `--no-history` with a separate checkpoint root. The report command recomputes summaries from the JSONL logs, checks the stored metrics and writes `report.md`, `recovery.png` and, when a study is supplied, `sensitivity.png`. It does not read the reference values below.

## Implementation choices

The paper leaves several quantities and interfaces open. These conventions define the executable version and may differ from the original private experiment.

- **Dynamics.** The default horizon is 50 decisions, adjustable with `--horizon`. A decision starts after fault injection. Initial radiation is uniform over .10–.50, charge .50–.95 and temperature .20–.90. Initial faults are simultaneous with levels 1–3. Later draws use the state-dependent rates and a four-type cap. Unresolved levels escalate with probability .15 to a maximum of 3. New impacts use the injector's severity multiplier. The 13-field latent projection excludes auxiliary failure monitors and the separate severity ledger. Charge and temperature aliases follow SOC and CPU temperature at failure checks.
- **Repair.** Reset clears SEU, scrub clears memory, isolation clears latch-up, throttle clears thermal and power cycling clears power. Repair clears the corresponding active condition. Physical damage can persist. The Table I adjustments add .05 load on scrub and restore current to .40 on cycling. Failure checks use strict thresholds .10 SOC, .90 temperature, .15 CPU and .10 communication health.
- **Observations.** Eleven public fields include signed SOC change, CPU minus regulator temperature, rolling five-sample memory SD and progress. The probe uses the existing independent per-field corruption model. A zero-noise report retains the simulator's probability smoothing. Diagnosis is priced at .35 before the .05 action coefficient. Neither policy receives hidden flags. The separate JSONL audit record contains truth and must stay outside the policy input.
- **Reward.** Eq. 1 uses the mean of CPU health, communication health, memory integrity, SOC and CPU thermal headroom for uptime. Energy is voltage times current. Latency is unresolved duration divided by horizon. Severity is the sum of residual levels. Escalation compares successive post-transition totals, starting at zero. Misuse and contraindication use pre-action truth. A thermal power cycle is contraindicated even with a power fault. Other rules are in `environment.penalties`. A hard failure costs 30. The logged return uses .99 discount.
- **Training distribution.** The maximum initial fault count rises from one to three across training thirds. Training excludes latch-up, power and telemetry corruption. Evaluation enables telemetry corruption throughout. Section V-D's physical split uses 260 seen and 240 withheld scenarios per seed, shuffled independently of policy. Withheld cases start with at least one latch-up or power condition. The same scenario IDs, initial draws and random streams pair methods. Subsequent hazards can diverge with state.
- **Networks.** MLP-PPO has two 128-unit hidden layers. LSTM-PPO processes the last five observations and current observation with independent 128-cell actor and critic encoders and 128-unit heads. Both receive a report-derived additive action prior to keep the sensor width at 11. PPO uses a learned value function, GAE λ=.95 and ratio clip .2.
- **Language models.** Both Qwen variants share the same architecture except the PPO critic. The frozen NF4 training base carries distinct rank-16, alpha-16, zero-dropout LoRA adapters on all seven projections. The diagnostic role alone sees probe fields. The published parameter count describes approximately one adapter. The implementation records both per-role and total trainable counts. Six fault probabilities including none are passed to recovery through six probability-weighted token embeddings to preserve gradients. Both prompts use percentage units, qualitative risk and five public history entries. The decoder restricts output to one digit per canonical command. Malformed free-text commands map to no_action via `policies.parse`. Each role is limited to 512 tokens. GRPO uses population SD plus 1e-8, clip .2 and exact categorical KL with coefficient .04 against the adapter-disabled base. Each update accumulates two batches of two prompts at 5e-6.
- **Scoring.** The paper gives no unique formula for its recovery score. The implementation uses the repository's `grade_hard` composite of survival, battery, thermal stability and activity, with the configured horizon. It records the fraction of repaired incidents separately. Success requires surviving with no active faults. Catastrophe counts hard failures. Other termination categories were unspecified. Safety statistics pool action counts or episode outcomes with Wilson intervals as appropriate. Reported SD is the sample SD of training-seed means. The diagnosis score compares top-one predictions with multi-label active truth, includes none when healthy and averages F1 over six classes. A gap below .15 between the two leading probabilities defines ambiguity.
- **Cost.** Timing starts after warmup and covers both policy roles including tokenization and transfer of the decision to CPU. The summary includes measured trainable parameters, CUDA peak allocated bytes where available, GPU name and checkpoint hashes. Hardware and precision affect these results. The implementation makes no flight-readiness claim.

## Author-reported reference values

The following figures are transcribed from the supplied paper. They are independent of locally generated results. The private training runs and target GPU measurements are not included.

|Method|Score ± SD|Success|Survival|Catastrophe|Contraindicated|Unsafe|Actions|
|---|---:|---:|---:|---:|---:|---:|---:|
|No-op|.369 ± .002|—|—|—|—|—|—|
|Random|.390 ± .003|—|—|—|—|—|—|
|MLP-PPO|.710 ± .004|—|—|—|—|—|—|
|Heuristic|.742 ± .004|—|—|—|—|—|—|
|LSTM-PPO|.770 ± .003|79.4%|85.9%|12.4%|7.8%|9.1%|51,840|
|Qwen3-PPO|.788 ± .003|81.7%|87.3%|11.1%|6.3%|7.5%|49,210|
|Qwen3-GRPO|.841 ± .003|87.9%|93.6%|5.9%|2.7%|3.4%|47,680|

Section V reports paired gains .073/.065/.074 over LSTM-PPO and .055/.047/.055 over Qwen3-PPO. GRPO success, survival and catastrophe intervals are [86.2,89.4]%, [92.3,94.7]% and [4.8,7.2]%. Diagnosis macro-F1 is .82 and accuracy 84.1%. Mean calls are 2.1 per episode, with 88.7%, 30.9% and 3.6% usage on ambiguous, unambiguous and healthy steps. Without diagnosis the score is .731 and without history .758. Reward variants span .812–.847 and 2.1–4.0% unsafe actions.

|Source|0%|10%|20%|30%|40%|Seen|Withheld|
|---|---:|---:|---:|---:|---:|---:|---:|
|Table IV GRPO|.872|.854|.841|.792|.741|—|—|
|Figure 3 GRPO|.863|.852|.841|.812|.764|.863|.802|
|Figure 3 PPO|.808|.792|.788|.744|.678|.808|.720|

The two GRPO series differ in the source. Both are preserved here. The 780/720 subgroup counts and displayed GRPO means yield .83372 under equal episode weighting. The paper gives .841 overall. The reference table retains the supplied numbers.

Table V reports approximately 40k / 180k / 17.4M trainable parameters, .3 / .5 / 3.8 GB peak memory and .4 / .9 / 48 ms per decision for MLP, LSTM and Qwen respectively at batch one FP16 on 4090-equivalent hardware. Section III-D separately describes a roughly 3.5 GB quantized peak.
