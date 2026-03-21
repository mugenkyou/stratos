"""
STRATOS Pure Causal RL — Step 2: Causal DAG Discovery
======================================================
Learns the causal structure of satellite telemetry using the PC algorithm.

Node indices match OBS_KEYS exactly:
  0  voltage              5  memory_integrity    10 memory_fault_flag
  1  current_draw         6  cpu_load            11 power_fault_flag
  2  battery_soc          7  seu_flag            12 recent_fault_count
  3  cpu_temperature      8  latchup_flag
  4  power_temperature    9  thermal_fault_flag

Fault nodes (targets): 7, 8, 9, 10, 11

Usage:
    python -m stratos.causal.dag_discovery --data data/telemetry.parquet --out data/dag.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import networkx as nx

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from stratos.environment.state_model import OBS_KEYS

try:
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.cit import fisherz
    _PC_OK = True
except ImportError:
    _PC_OK = False

NODE_NAMES  = list(OBS_KEYS)
FAULT_NODES = [7, 8, 9, 10, 11]

# Domain-expert fallback DAG (used if causal-learn not installed)
_EXPERT_EDGES = [
    (6, 3), (3, 9), (1, 4), (1, 8),
    (0, 11), (2, 11), (5, 10), (5, 7),
    (12, 7), (12, 8), (4, 9),
]


def build_expert_dag() -> nx.DiGraph:
    G = nx.DiGraph()
    G.add_nodes_from(range(len(NODE_NAMES)))
    G.add_edges_from(_EXPERT_EDGES)
    return G


class CausalDAGLearner:
    """Learns a causal DAG from telemetry using the PC algorithm."""

    def __init__(self, alpha: float = 0.05, max_samples: int = 50_000):
        self.alpha       = alpha
        self.max_samples = max_samples
        self.dag: nx.DiGraph | None = None

    def fit(self, data_path: str) -> nx.DiGraph:
        print(f"\n[DAG] Loading {data_path}")
        df   = pd.read_parquet(data_path)[list(OBS_KEYS)].dropna()
        if len(df) > self.max_samples:
            df = df.sample(n=self.max_samples, random_state=42)
        print(f"[DAG] {len(df):,} samples  ->  running PC (alpha={self.alpha})")

        if not _PC_OK:
            print("[DAG] causal-learn not installed — using expert DAG")
            self.dag = build_expert_dag()
        else:
            data  = df.values.astype(np.float64)
            cg    = pc(data, alpha=self.alpha, indep_test=fisherz,
                       stable=True, show_progress=True)
            self.dag = self._adj_to_nx(cg.G.graph)

        print(f"[DAG] {self.dag.number_of_edges()} edges learned")
        self._print_fault_parents()
        return self.dag

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"dag": self.dag}, f)
        print(f"[DAG] Saved -> {path}")

    @classmethod
    def load(cls, path: str) -> "CausalDAGLearner":
        with open(path, "rb") as f:
            d = pickle.load(f)
        obj = cls()
        obj.dag = d["dag"]
        return obj

    def get_fault_parents(self) -> Dict[int, List[int]]:
        return {fn: list(self.dag.predecessors(fn)) for fn in FAULT_NODES}

    def get_causal_feature_set(self) -> List[int]:
        relevant: Set[int] = set(FAULT_NODES)
        relevant.add(12)
        for fn in FAULT_NODES:
            for p in self.dag.predecessors(fn):
                relevant.add(p)
                for gp in self.dag.predecessors(p):
                    relevant.add(gp)
        return sorted(relevant)

    def _adj_to_nx(self, adj: np.ndarray) -> nx.DiGraph:
        n = len(NODE_NAMES)
        G = nx.DiGraph()
        G.add_nodes_from(range(n))
        for i in range(n):
            for j in range(n):
                if i != j:
                    if adj[i, j] == -1 and adj[j, i] == 1:
                        G.add_edge(i, j)
                    elif adj[i, j] == 1 and adj[j, i] == 1 and i < j:
                        G.add_edge(i, j)
        return G

    def _print_fault_parents(self) -> None:
        print("[DAG] Fault parents:")
        for fn, ps in self.get_fault_parents().items():
            print(f"  {NODE_NAMES[fn]:<25} <- {[NODE_NAMES[p] for p in ps]}")
        fs = self.get_causal_feature_set()
        print(f"[DAG] Causal feature set ({len(fs)}/13): {[NODE_NAMES[i] for i in fs]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",  default="data/telemetry.parquet")
    parser.add_argument("--out",   default="data/dag.pkl")
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    l = CausalDAGLearner(alpha=args.alpha)
    l.fit(args.data)
    l.save(args.out)
