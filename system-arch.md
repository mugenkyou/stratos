# STRATOS Project

## Architecture and System Overview

---

# 1. System Vision

STRATOS is a structured simulation and autonomous decision framework designed to evaluate radiation-induced fault recovery in satellite subsystems. The system combines a controlled satellite environment model with reinforcement learning and structured causal reasoning to benchmark recovery performance against traditional rule-based methods.

The architecture is modular by design. Each component is independently testable and replaceable, ensuring scalability and maintainability throughout the two-semester development cycle.

---

# 2. High-Level Architecture

The STRATOS system is divided into five primary layers:

1. Simulation Environment Layer
2. Fault Injection Layer
3. Decision Layer (Agent Layer)
4. Evaluation and Metrics Layer
5. Optional Hardware Integration Layer

Each layer has a clearly defined responsibility and interface.

---

# 3. Simulation Environment Layer

The Simulation Environment Layer models the internal behavior of satellite subsystems using a discrete time-step dynamical system.

Subsystems modeled include:

* Power subsystem (battery state, energy consumption)
* Thermal subsystem (temperature evolution)
* Processing subsystem (CPU health, memory integrity)
* Communication subsystem (signal reliability)

At each time step, subsystem states evolve based on:

* Previous state values
* Causal dependencies between subsystems
* Radiation-induced disturbances
* Applied recovery actions

The environment exposes a standardized interaction interface (reset, step) compatible with reinforcement learning frameworks.

---

# 4. Fault Injection Layer

The Fault Injection Layer introduces radiation-like disturbances into the environment.

Fault types include:

* Single Event Upset (transient computational corruption)
* Latch-up event (power surge and thermal escalation)
* Telemetry corruption (sensor-level distortion)

Fault injection is stochastic but parameter-controlled, allowing reproducible experimental conditions under varying radiation intensity scenarios.

Faults propagate through subsystem equations rather than being independently scripted, preserving cause–effect consistency.

---

# 5. Decision Layer (Agent Layer)

The Decision Layer determines recovery actions based on observed telemetry.

Three decision strategies are supported:

* Rule-Based FDIR (static thresholds and predefined logic)
* Standard Reinforcement Learning (model-free policy learning)
* Causal-Constrained Reinforcement Learning (RL guided by structured causal relationships)

The agent receives observed telemetry and outputs a recovery action at each time step. Actions may include load reduction, subsystem reset, mode switching, or reconfiguration.

Training of reinforcement learning agents occurs externally (cloud or development machine). During deployment, inference-only models may be executed on embedded hardware platforms.

---

# 6. Evaluation and Metrics Layer

The Evaluation Layer benchmarks performance across decision strategies using standardized metrics.

Key evaluation objectives:

* Measure recovery success rate
* Measure time to stabilize
* Measure intervention efficiency
* Compare system uptime
* Conduct ablation analysis to validate causal contribution

All strategies are evaluated under identical fault distributions and environmental conditions to ensure fairness.

---

# 7. Optional Hardware Integration Layer

The architecture supports optional hardware-in-the-loop validation using a Raspberry Pi as a surrogate onboard computer.

In this configuration:

* The simulation runs on the development system.
* Telemetry is transmitted to the Raspberry Pi.
* The Raspberry Pi executes inference using the trained model.
* Selected actions are returned to the simulation.

This layer validates embedded feasibility without altering the core simulation logic.

---

# 8. Data Flow Overview

The system operates in a closed-loop cycle:

1. Simulation updates subsystem state.
2. Fault injection may modify state.
3. Observed telemetry is generated.
4. Agent selects recovery action.
5. Action is applied to environment.
6. Metrics are logged.

This cycle continues until mission termination or recovery completion.

---

# 9. Design Principles

The STRATOS architecture is guided by the following principles:

* Modularity: Each component can be developed independently.
* Reproducibility: Experiments must be repeatable under fixed configurations.
* Measurability: All performance improvements must be quantified.
* Scope Control: Hardware integration does not interfere with core algorithm development.
* Research Focus: Priority is given to demonstrating measurable improvement over rule-based baselines.

---

# 10. System Positioning

STRATOS is positioned as a simulation-based research framework with optional embedded validation capability. It is not a flight-certified satellite system. Instead, it provides a controlled experimental platform for studying causal reinforcement learning in radiation-induced fault recovery scenarios.

The architecture ensures scalability from basic simulation experiments to advanced causal-RL benchmarking without requiring structural redesign.
