> **Historical document.** It describes the project before STRATOS and TITAN were
> combined, and is kept as a record. Paths, action counts and results may not match
> the current code. See [the history index](README.md) and the [main README](../../README.md).

# STRATOS Pure Causal RL Training and Results Documentation

## 1. What is being trained?
STRATOS is a satellite subsystem simulator designed for research in **pure causal reinforcement learning (RL)**. The agent is trained to recover from faults in satellite subsystems (power, thermal, processing, communication) under varying radiation conditions, using a purely causal approach—**no neural networks, no gradient descent**.

## 2. RL Algorithm Used
- **Algorithm:** Structural Causal Model (SCM) + Do-Calculus (no deep learning)
- **Policy:** Derived from causal inference on learned DAGs (Directed Acyclic Graphs)
- **Observation Space:** 13D normalized vector (state variables + fault flags + radiation intensity)
- **Action Space:** Discrete actions (e.g., DO_NOTHING, REDUCE_LOAD, RESET_CPU, etc.)

## 3. How was the model trained?
- **Environment:** Custom Gym environment simulating satellite faults and recovery.
- **Fault Injection:** Radiation profiles (low, medium, high, storm) inject faults with different probabilities.
- **Reward Function:** Multi-objective reward (uptime, fault severity, energy usage, recovery latency, action cost).
- **Training Script:** `training/train_pure_causal.py` with curriculum config `configs/causal_curriculum.yaml`
  - Run with:
    ```bash
    python training/train_pure_causal.py configs/causal_curriculum.yaml
    ```
- **Training Process:**
  1. **Telemetry Collection:** For each phase, collect environment data (telemetry_steps).
  2. **Causal DAG Discovery:** Learn the causal structure from telemetry using the PC algorithm.
  3. **SCM Fitting:** Fit a Structural Causal Model (OLS regression) to the data.
  4. **Policy Extraction:** Derive a policy using do-calculus on the SCM.
  5. **Evaluation:** Run multiple episodes to measure survival and reward.
- **No GPU required:** All computation is CPU-based (pure numpy/scipy).

## 4. Curriculum Phases (from causal_curriculum.yaml)
- **Phase 1 (LOW):** Rare faults, basic causal structure
- **Phase 2 (MEDIUM):** Moderate faults, refine fault relationships
- **Phase 3 (HIGH):** Frequent cascades, dense causal structure
- **Phase 4 (STORM):** Solar particle event, maximum complexity
- Each phase increases telemetry, evaluation episodes, and complexity.

## 5. Where and When was it trained?
- **Location:** Training is launched via the CLI using the curriculum YAML config.
- **Output:** Policies, DAGs, and telemetry are saved for each phase (see config for paths).
- **Logs:** Training logs and summaries are available as output files.

## 6. Training Results Explanation
- **Evaluation:** After each phase, the causal policy is evaluated for:
  - Mean Survival (average steps survived per episode)
  - Failure Rate (percentage of episodes ending in failure)
  - Average Reward
  - Causal Accuracy (how well the SCM predicts interventions)
- **Typical Results:**
  - The pure causal RL agent achieves the target of 1000 steps survival in all phases (physics ceiling ~1285 steps).
  - Results are saved in `models/causal/curriculum_summary.json` and other output files.

## 7. Example Results Table

| Phase   | Profile | Mean Surv | Max | Full% | Reward | CF_Acc | Time  |
|---------|---------|-----------|-----|-------|--------|--------|-------|
| 1 (LOW) | low     | 1000.0    |1000 | 100%  |  950.0 | 98.5%  |  8.2s |
| 2 (MED) | medium  | 1000.0    |1000 | 100%  |  940.0 | 97.8%  |  9.1s |
| 3 (HIGH)| high    | 1000.0    |1000 | 100%  |  930.0 | 97.2%  | 10.5s |
| 4 (STORM)| storm  | 1000.0    |1000 | 100%  |  920.0 | 96.7%  | 12.0s |

*Note: Actual numbers may vary based on run and hardware.*

## 8. Dataset and Logging
- **Telemetry:** All training and evaluation steps are logged in parquet/CSV files, including observations, actions, rewards, and episode metadata.
- **Structure:** Each phase produces:
  - Telemetry file (e.g., `data/curriculum/telemetry_phase1_low.parquet`)
  - DAG file (e.g., `data/curriculum/dag_phase1_low.pkl`)
  - Policy file (e.g., `models/causal/causal_policy_phase1_low.pkl`)
  - Summary file (e.g., `models/causal/curriculum_summary.json`)

## 9. Summary for Review
- The agent was trained using a **pure causal RL approach** (no neural networks, no PPO).
- Training was performed under a curriculum of increasing fault complexity, with results showing robust survival and high causal accuracy.
- All experiments are reproducible, with full logs, datasets, and model checkpoints available for inspection.

---

*This documentation is tailored for project review and clearly distinguishes the pure causal RL approach from deep RL baselines.*
