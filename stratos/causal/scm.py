"""
STRATOS Pure Causal RL — Structural Causal Model + Do-Calculus Policy
======================================================================
THIS IS PURE CAUSAL RL. NO NEURAL NETWORK. NO GRADIENT DESCENT.

Policy logic (final):
  core_state.temperature > 0.80  -> LOAD_SHEDDING  (thermal prevention)
  core_state.cpu_health  < 0.30  -> SUBSYSTEM_RESET (cpu recovery)
  core_state.battery     < 0.20  -> LOAD_SHEDDING  (battery conservation)
  fault_sum == 0                 -> NO_ACTION
  fault_sum >= 2                 -> ISOLATE_SUBSYSTEM (multi-fault)
  fault_sum == 1                 -> do-calculus over 7 actions
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import networkx as nx
import numpy as np

from stratos.causal.dag_discovery import FAULT_NODES, NODE_NAMES
from stratos.environment.actions import ActionType

ACTION_DO_EFFECTS: Dict[int, Dict[int, float]] = {
    0: {},
    1: {6: -0.10, 7: -0.80},
    2: {5: +0.20, 10: -0.90, 6: +0.05},
    3: {6: -0.30, 3: -0.05,  1: -0.10},
    4: {1: -0.30, 8: -1.00,  11: -0.80, 0: +0.10},
    5: {3: -0.15, 4: -0.10,  9: -0.60,  6: -0.30},
    6: {7: -1.0, 8: -1.0, 9: -1.0, 10: -1.0, 11: -1.0, 6: -0.25},
}

ACTION_BATTERY_COST = {
    0: 0.002, 1: 0.017, 2: 0.007,
    3: 0.007, 4: 0.102, 5: 0.012, 6: 0.010,
}


class StructuralCausalModel:
    """
    Linear SCM fitted from telemetry via OLS. Used for do-calculus.

    graph_origin says where the DAG came from: "learned" (PC algorithm),
    "expert" (the built-in fallback), "manual", or "unknown" for models saved
    before the origin was recorded.
    """

    graph_origin = "unknown"    # class default: historical pickles lack the attribute

    def __init__(self, dag: nx.DiGraph, graph_origin: str = "manual"):
        self.dag        = dag
        self.graph_origin = graph_origin
        self.weights:   Dict[int, np.ndarray] = {}
        self.biases:    Dict[int, float]      = {}
        self.noise_std: Dict[int, float]      = {}
        self._fitted    = False

    def fit(self, data: np.ndarray) -> None:
        """Fit Xi = f(PA(Xi)) for all 13 nodes via OLS."""
        print("[SCM] Fitting structural equations...")
        for node in range(len(NODE_NAMES)):
            parents = list(self.dag.predecessors(node))
            if not parents:
                self.weights[node]   = np.array([])
                self.biases[node]    = float(data[:, node].mean())
                self.noise_std[node] = float(data[:, node].std() + 1e-8)
            else:
                X      = np.column_stack([data[:, p] for p in parents])
                y      = data[:, node]
                X_bias = np.column_stack([X, np.ones(len(X))])
                coeffs, *_ = np.linalg.lstsq(X_bias, y, rcond=None)
                self.weights[node]   = coeffs[:-1]
                self.biases[node]    = float(coeffs[-1])
                residuals            = y - X_bias @ coeffs
                self.noise_std[node] = float(residuals.std() + 1e-8)
        self._fitted = True
        print(f"[SCM] Fitted {len(NODE_NAMES)} structural equations")

    def do_intervene(
        self,
        obs:       np.ndarray,
        action:    int,
        n_samples: int = 500,
        rng:       "np.random.Generator | None" = None,
    ) -> np.ndarray:
        """E[state | do(action=a), obs=s] via Monte Carlo."""
        rng = rng if rng is not None else np.random.default_rng()
        if not self._fitted:
            result = obs.copy()
            for idx, delta in ACTION_DO_EFFECTS.get(action, {}).items():
                result[idx] = float(np.clip(result[idx] + delta, 0.0, 1.0))
            return result

        try:
            topo_order = list(nx.topological_sort(self.dag))
        except nx.NetworkXUnfeasible:
            topo_order = list(range(len(NODE_NAMES)))

        samples  = np.tile(obs.copy(), (n_samples, 1))

        for idx, delta in ACTION_DO_EFFECTS.get(action, {}).items():
            samples[:, idx] = np.clip(obs[idx] + delta, 0.0, 1.0)

        do_nodes = set(ACTION_DO_EFFECTS.get(action, {}).keys())

        for node in topo_order:
            if node in do_nodes:
                continue
            parents = list(self.dag.predecessors(node))
            if not parents:
                continue
            w        = self.weights[node]
            b        = self.biases[node]
            std      = self.noise_std[node]
            pa_vals  = np.column_stack([samples[:, p] for p in parents])
            pred     = pa_vals @ w + b
            noise    = rng.normal(0, std * 0.05, n_samples)
            samples[:, node] = np.clip(pred + noise, 0.0, 1.0)

        return samples.mean(axis=0)


class PureCausalPolicy:
    """
    Pure Causal RL Policy. Zero neural network. Zero gradient descent.

    OPTIMIZED selection logic for maximum survival:
      1. legacy temp > 0.35  -> LOAD_SHEDDING (very early thermal intervention)
      2. cpu_health  < 0.35  -> SUBSYSTEM_RESET (earlier CPU recovery)
      3. battery     < 0.15  -> NO_ACTION (conserve at critical levels)
      4. no faults           -> NO_ACTION (save battery)
      5. 2+ faults           -> ISOLATE_SUBSYSTEM immediately
      6. 1 fault             -> do-calculus scores all 7 actions
    """

    def __init__(self, scm: StructuralCausalModel, track: str = "privileged",
                 estimator_limits: Optional[Dict[str, float]] = None):
        self.scm       = scm
        self.track     = track    # which observations the equations were fitted on
        self.estimator_limits = estimator_limits or {}
        self.reset(0)
        self.n_actions = 7
        self._costs    = {0: 0.0, 1: 0.5, 2: 0.4, 3: 0.3, 4: 0.8, 5: 0.2, 6: 1.0}

    def reset(self, seed: Optional[int] = None) -> None:
        """Seed the Monte Carlo sampling."""
        self._rng = np.random.default_rng(seed)

    def select_action(
        self,
        obs:        np.ndarray,
        core_state  = None,
    ) -> Tuple[int, Dict]:

        fault_flags = obs[FAULT_NODES]
        fault_sum   = float(fault_flags.sum())
        battery     = float(obs[2])  # Observation battery_soc (may differ from actual)

        # ── Legacy state overrides (actual failure variables) ──────────────────
        if core_state is not None:
            t = core_state.temperature
            b = core_state.battery_level  # Use ACTUAL battery level for decisions
            c = core_state.communication_health
            battery = b  # Override obs battery with actual battery

            # At critical battery, conserve - NO actions (each action costs battery)
            if b < 0.15:
                return 0, {"reason": "battery_critical_conserve", "fault_scores": {}}

            # LOAD_SHEDDING reduces legacy temp aggressively
            # Threshold 0.40 — early intervention prevents thermal runaway
            if t > 0.40:
                return 3, {"reason": "thermal_prevention", "fault_scores": {}}

            # Earlier CPU recovery threshold
            if core_state.cpu_health < 0.35:
                return 1, {"reason": "cpu_health_critical", "fault_scores": {}}

            # ── Comms protection: avoid actions that drain comms when low ─────
            # ISOLATE_SUBSYSTEM costs -0.10 comms, SUBSYSTEM_RESET costs -0.10 comms
            # Protect when comms < 0.50 to ensure survival margin
            comms_safe_for_isolate = c >= 0.50
            comms_safe_for_reset = c >= 0.40
        else:
            comms_safe_for_isolate = True
            comms_safe_for_reset = True

        # ── No faults ──────────────────────────────────────────────────────────
        if fault_sum == 0.0:
            return 0, {"reason": "no_fault", "fault_scores": {}}

        # ── Multiple faults — isolate only if comms healthy ───────────────────
        if fault_sum >= 2.0:
            if comms_safe_for_isolate:
                return 6, {"reason": "multi_fault_isolate", "fault_scores": {}}
            elif comms_safe_for_reset:
                # Comms too low for isolate - use SUBSYSTEM_RESET
                return 1, {"reason": "multi_fault_comms_protect", "fault_scores": {}}
            else:
                # Comms critical - use LOAD_SHEDDING (no comms penalty)
                return 3, {"reason": "multi_fault_comms_critical", "fault_scores": {}}

        # ── Single fault — battery-weighted do-calculus ────────────────────────
        scores: Dict[int, float] = {}
        for a in range(self.n_actions):
            predicted    = self.scm.do_intervene(obs, a, n_samples=300, rng=self._rng)
            fault_score  = float(predicted[FAULT_NODES].sum())
            noop_penalty = 0.3 if a == 0 else 0.0

            # Block POWER_CYCLE when battery < 0.40 unless latchup active
            # POWER_CYCLE costs -0.10 battery, so block more aggressively
            latchup_active = obs[8] > 0.5
            battery_block  = 999.0 if (a == 4 and battery < 0.60
                                        and not latchup_active) else 0.0

            # Extra penalty for POWER_CYCLE based on battery level
            # Scale penalty: at battery 0.8, penalty=0.1; at battery 0.5, penalty=0.5
            power_cycle_penalty = 0.0
            if a == 4:
                power_cycle_penalty = max(0, (0.9 - battery)) * 1.0

            # Block ISOLATE_SUBSYSTEM when comms low (protects from comms collapse)
            comms_block = 999.0 if (a == 6 and not comms_safe_for_isolate) else 0.0

            # Block SUBSYSTEM_RESET when comms very low
            reset_block = 999.0 if (a == 1 and not comms_safe_for_reset) else 0.0

            scores[a] = (fault_score
                         + 0.05 * self._costs[a]
                         + noop_penalty
                         + battery_block
                         + comms_block
                         + reset_block
                         + power_cycle_penalty)

        best_action = min(scores, key=scores.__getitem__)

        return best_action, {
            "reason":              "causal_selection",
            "fault_scores":        {ActionType(a).name: round(s, 4)
                                    for a, s in scores.items()},
            "chosen":              ActionType(best_action).name,
            "fault_sum_before":    fault_sum,
            "predicted_fault_sum": round(scores[best_action], 4),
            "battery":             round(battery, 4),
        }

    def save(self, path: "str | Path") -> None:
        """Write the policy as JSON. Unlike a pickle, it cannot run code when loaded."""
        scm = self.scm
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "format": "stratos-causal-v1",
            "track": self.track,
            "graph_origin": scm.graph_origin,
            "nodes": NODE_NAMES,
            "edges": sorted([int(a), int(b)] for a, b in scm.dag.edges),
            # Weights follow this parent order.
            "parents": {str(n): [int(p) for p in scm.dag.predecessors(n)] for n in scm.weights},
            "weights": {str(n): np.asarray(w).tolist() for n, w in scm.weights.items()},
            "biases": {str(n): b for n, b in scm.biases.items()},
            "noise_std": {str(n): v for n, v in scm.noise_std.items()},
            "estimator_limits": self.estimator_limits,
        }, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: "str | Path") -> "PureCausalPolicy":
        """
        Load a policy. ``.pkl`` files are the historical format: they are
        pickles, so only load ones you trust. They were fitted on privileged
        data and do not say where their graph came from.
        """
        if str(path).endswith(".pkl"):
            with open(path, "rb") as f:
                return cls(pickle.load(f)["scm"])
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("format") != "stratos-causal-v1" or d["nodes"] != NODE_NAMES:
            raise ValueError(f"{path} is not a STRATOS causal policy")
        dag = nx.DiGraph()
        dag.add_nodes_from(range(len(NODE_NAMES)))
        for node, parents in d["parents"].items():
            dag.add_edges_from((p, int(node)) for p in parents)
        scm = StructuralCausalModel(dag, d["graph_origin"])
        scm.weights = {int(n): np.array(w) for n, w in d["weights"].items()}
        scm.biases = {int(n): b for n, b in d["biases"].items()}
        scm.noise_std = {int(n): v for n, v in d["noise_std"].items()}
        scm._fitted = True
        return cls(scm, d["track"], d["estimator_limits"])
