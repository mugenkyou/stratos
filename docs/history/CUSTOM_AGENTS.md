> **Historical document.** It describes the project before STRATOS and TITAN were
> combined, and is kept as a record. Paths, action counts and results may not match
> the current code. See [the history index](README.md) and the [main README](../../README.md).

# STRATOS Custom Agent Integration Guide

This guide is designed for external researchers and engineers who wish to evaluate their custom Reinforcement Learning (RL) algorithms or heuristic policies within the STRATOS satellite fault recovery environment.

STRATOS is fully compliant with the [Gymnasium (Gym)](https://gymnasium.farama.org/) API, making it trivial to drop in standard RL libraries (like Stable Baselines 3, Ray RLlib, or CleanRL) or to write bespoke agent loops.

---

## 1. Environment Initialization

To test your agent, you first need to instantiate the STRATOS environment. The environment requires a `FaultInjector` configured with a specific radiation profile to dictate the frequency and severity of subsystem faults.

```python
import gymnasium as gym
from stratos.environment import StratosGymEnv, FaultInjector, INTENSITY_PROFILES

# Select a radiation profile: "low", "medium", "high", or "storm"
profile_config = INTENSITY_PROFILES["medium"]

# Initialize the environment
env = StratosGymEnv(
    fault_injector=FaultInjector(profile_config),
    reward_version="v2",  # 'v2' = multi-objective research reward, 'v1' = baseline survival
    max_steps=1000        # Maximum episode length
)

# Standard Gym reset and step mechanics
obs, info = env.reset(seed=42)
```

## 2. Understanding the Interface

Your agent must be compatible with the following spaces:

*   **Observation Space**: `Box(0.0, 1.0, (13,), float32)`
    A 13-dimensional vector representing normalized telemetry (battery, temperatures, CPU load) and boolean flags indicating active hardware faults.
*   **Action Space**: `Discrete(7)`
    7 discrete recovery actions ranging from `0` (No Action) to `6` (Isolate Subsystem).

> **Note:** For a complete breakdown of the mathematical physics transitions, the 13 observation variables, and the specific reward formulations, please see [ARCHITECTURE.md](./ARCHITECTURE.md).

---

## 3. Creating a Custom Policy Wrapper

If you are not using a standard library like Stable Baselines 3 (which integrates natively via `env.step(model.predict(obs))`), you should wrap your custom algorithm in a callable interface that accepts an observation array and returns an integer action.

### Example: A Custom Heuristic Agent

```python
import numpy as np

class MyCustomAgent:
    def __init__(self):
        self.name = "my_custom_algorithm_v1"

    def predict(self, obs, deterministic=True):
        """
        Takes a 13D numpy array observation and returns a discrete action [0-6]
        """
        # obs[7] is the Single Event Upset (SEU) flag
        seu_active = obs[7] > 0.5 
        
        # obs[8] is the Latch-up flag
        latchup_active = obs[8] > 0.5

        if latchup_active:
            action = 4 # POWER_CYCLE
        elif seu_active:
            action = 2 # MEMORY_SCRUB
        else:
            action = 0 # NO_ACTION
            
        return action
        
my_agent = MyCustomAgent()
```

---

## 4. Benchmarking Against Baselines

STRATOS includes a powerful `ExperimentRunner` that automatically generates 41-column telemetry datasets, computes research metrics, and saves results in a predictable directory structure.

This is the **recommended** way to test your agent, as it automatically pits your algorithm against the STRATOS built-in baselines.

```python
from stratos.research.experiments import ExperimentRunner
from stratos.research.policies import no_action_policy, heuristic_policy, make_random_policy

# 1. Initialize the runner
runner = ExperimentRunner(env, base_dir="runs", fmt="csv")

# 2. Define the dictionary of policies to benchmark
policies_to_test = {
    "no_action": no_action_policy,
    "heuristic": heuristic_policy,
    "random": make_random_policy(seed=42),
    "my_custom_agent": my_agent.predict  # <-- Pass your algorithm's prediction function here
}

# 3. Fire off the experiment
print("Running benchmark...")
results = runner.run_comparison(
    experiment_name="custom_agent_benchmark",
    policies=policies_to_test,
    n_episodes=50,
    seed=42
)

# 4. Review programmatic results
print("\n--- Final Metrics ---")
for policy_name, metrics in results.items():
    print(f"{policy_name}: Mean Survival = {metrics.mean_survival:.1f} steps, "
          f"Fault Recovery Rate = {metrics.fault_recovery_rate:.1%}")
```

---

## 5. Visualizing Your Algorithm's Performance

Once the `ExperimentRunner` completes, it will write the results to:
`runs/custom_agent_benchmark/<timestamp>/`

Because the datasets conform strictly to the STRATOS 41-column schema, **your custom agent's results immediately work with the developer dashboard.**

1. Start the UI:
   ```bash
   streamlit run stratos/ui/control_panel.py
   ```
2. Navigate to **Policy Comparison** to see how your agent stacks up in terms of survival rates and energy usage.
3. Navigate to **Action Distribution** to ensure your custom agent isn't mode-collapsing (e.g., repeatedly selecting the same action).
4. Navigate to **Fault Analysis** to evaluate exactly which types of radiation faults your algorithm struggles to recover from.
