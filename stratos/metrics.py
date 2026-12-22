"""
Outcome metrics and statistics.

Everything here is computed from logs, never from the live simulator, so
anyone can recompute a published result from its files.

Recovery
--------
Each fault event gets one outcome:
  recovered     the variables it damaged returned to their value before the
                fault, or to the normal operating limit if that is easier, and
                stayed there for STABLE_STEPS steps
  unrecovered   they had not when the episode ended
  absorbed      the fault never pushed a variable out of that range, so there
                was nothing to recover; left out of the recovery rate
  not_reached   scheduled for after the spacecraft was lost; counts as not
                recovered, so failing early cannot raise the rate

Taking an action earns nothing by itself. Some faults fade without help, so
read a recovery rate next to the no_action controller on the same seeds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from stratos.contracts import COMMAND_TO_ACTION
from stratos.environment.custom_faults import CUSTOM_FAULTS

STABLE_STEPS = 5

# fault -> (variable, direction, operating limit, tolerance)
#   direction +1: recovered when value >= min(before, limit) - tolerance
#   direction -1: recovered when value <= max(before, limit) + tolerance
# Tolerances cover the physics noise (0.01 on temperature and voltage). Charge
# lost from battery_level is left out: the simulator never recharges it.
RECOVERY_RULES: Dict[str, tuple] = {
    "SEU": (("cpu_health", +1, 1.0, 0.005), ("memory_integrity", +1, 1.0, 0.005)),
    "LATCH_UP": (("temperature", -1, 0.0, 0.005), ("current_draw", -1, 0.45, 0.02)),
    "THERMAL_RUNAWAY": (("cpu_temperature", -1, 0.60, 0.03),),
    "MEMORY_CORRUPTION": (("memory_integrity", +1, 1.0, 0.005),),
    "POWER_FAULT": (("voltage", +1, 1.0, 0.03), ("voltage", -1, 0.85, 0.03),
                    ("battery_soc", +1, 1.0, 0.01)),
}


def recovery_of(fault: str, step: int, truth: Mapping[str, Any],
                stable_steps: int = STABLE_STEPS) -> Dict[str, Any]:
    """
    Lifecycle of one fault event. truth[variable][t] is the true state after
    step t (t = 0 is the reset state); the fault fired during ``step``.
    """
    ok: Any = None
    impact = 0.0
    rules = RECOVERY_RULES.get(fault) or CUSTOM_FAULTS[fault].recovery
    for variable, direction, limit, tolerance in rules:
        values = np.asarray(truth[variable], dtype=float)
        before, after = values[step - 1], values[step:]
        if direction > 0:
            within = after >= min(before, limit) - tolerance
        else:
            within = after <= max(before, limit) + tolerance
        impact = max(impact, float(direction * (before - after[0])))
        ok = within if ok is None else ok & within
    run = 0
    for i, good in enumerate(ok):
        run = run + 1 if good else 0
        if run == stable_steps:
            resolved = step + i - stable_steps + 1
            return {"outcome": "recovered" if resolved > step else "absorbed",
                    "resolved_at": resolved, "confirmed_at": step + i,
                    "steps_to_recovery": resolved - step, "impact": impact}
    return {"outcome": "unrecovered", "resolved_at": None, "confirmed_at": None,
            "steps_to_recovery": None, "impact": impact}


def outcome_counts(faults: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts = dict.fromkeys(("recovered", "unrecovered", "absorbed", "not_reached"), 0)
    for f in faults:
        counts[f["outcome"]] += 1
    return counts


@dataclass
class Episode:
    """One episode as read from the logs. Arrays are indexed by step."""

    controller: str
    seed: int
    steps: Mapping[str, np.ndarray]     # public log
    truth: Mapping[str, np.ndarray]     # audit log
    faults: List[Dict[str, Any]]        # events with their lifecycle
    terminated: bool = False
    status: str = "completed"           # completed | error | timeout | cancelled
    reason: str = ""
    max_steps: int = 0
    mission: Optional[str] = None
    cell: str = ""                      # benchmark cell, when several are pooled
    cache: Dict[str, Any] = field(default_factory=dict)

    @property
    def actions(self) -> np.ndarray:
        """Actions taken; the final row has none."""
        a = np.asarray(self.steps["action"], dtype=float)
        return a[~np.isnan(a)].astype(int)

    @property
    def healthy(self) -> np.ndarray:
        """True for each action taken while no fault was active or unresolved."""
        if "healthy" not in self.cache:
            n = len(self.actions)
            mask = np.ones(n, dtype=bool)
            for f in self.faults:
                end = f["resolved_at"]
                mask[f["step"]: n if end is None else int(end)] = False
            for flag in ("thermal_fault_flag", "memory_fault_flag", "power_fault_flag"):
                mask &= np.asarray(self.truth[flag][:n]) < 0.5
            self.cache["healthy"] = mask
        return self.cache["healthy"]


# ---------------------------------------------------------------------------
# Metrics. Each returns one number per episode, or NaN when it is undefined.
# ---------------------------------------------------------------------------

METRICS: Dict[str, Callable[[Episode], float]] = {}


def register_metric(name: str):
    """Add an episode metric: ``f(episode) -> float``."""
    def decorator(f):
        if name in METRICS and METRICS[name] is not f:
            raise ValueError(f"Metric {name!r} is already registered")
        METRICS[name] = f
        return f
    return decorator


@register_metric("recovery_rate")
def recovery_rate(e: Episode) -> float:
    """Recovered / (recovered + unrecovered + not reached). NaN when no fault did damage."""
    n = outcome_counts(e.faults)
    total = n["recovered"] + n["unrecovered"] + n["not_reached"]
    return n["recovered"] / total if total else float("nan")


@register_metric("steps_to_recovery")
def steps_to_recovery(e: Episode) -> float:
    """Mean steps until recovery, over recovered events only."""
    times = [f["steps_to_recovery"] for f in e.faults if f["outcome"] == "recovered"]
    return float(np.mean(times)) if times else float("nan")


@register_metric("survival")
def survival(e: Episode) -> float:
    """1 when the episode reached its step limit without a hardware failure."""
    return float(e.status == "completed" and not e.terminated)


@register_metric("steps_survived")
def steps_survived(e: Episode) -> float:
    return float(len(e.actions))


@register_metric("min_battery")
def min_battery(e: Episode) -> float:
    """Lowest true charge of the battery whose depletion ends the mission."""
    return float(np.min(e.truth["battery_level"]))


@register_metric("min_battery_soc")
def min_battery_soc(e: Episode) -> float:
    """Lowest true value of the battery_soc telemetry channel."""
    return float(np.min(e.truth["battery_soc"]))


@register_metric("unsafe_action_rate")
def unsafe_action_rate(e: Episode) -> float:
    """Share of steps with an action that breaks a safety rule."""
    a = e.actions
    if not len(a):
        return float("nan")
    truth = {k: np.asarray(v)[:len(a)] for k, v in e.truth.items()}
    cycle, scrub = a == COMMAND_TO_ACTION["power_cycle"], a == COMMAND_TO_ACTION["memory_scrub"]
    reset, isolate = a == COMMAND_TO_ACTION["reset"], a == COMMAND_TO_ACTION["isolate"]
    thermal = truth["thermal_fault_flag"] > 0.5
    unsafe = (
        ((cycle | scrub) & thermal)                                      # adds heat during a thermal fault
        | (cycle & (truth["battery_level"] < 0.25))                      # costs 0.10 of charge
        | ((reset | isolate) & (truth["communication_health"] < 0.25))   # costs 0.10 of link quality
        | ((cycle | reset) & e.healthy)                                  # raises load on a healthy spacecraft
    )
    return float(unsafe.mean())


@register_metric("diagnoses")
def diagnoses(e: Episode) -> float:
    return float((e.actions == COMMAND_TO_ACTION["diagnose"]).sum())


@register_metric("unnecessary_diagnoses")
def unnecessary_diagnoses(e: Episode) -> float:
    """Diagnose calls while the spacecraft was healthy."""
    return float(((e.actions == COMMAND_TO_ACTION["diagnose"]) & e.healthy).sum())


@register_metric("diagnosis_accuracy")
def diagnosis_accuracy(e: Episode) -> float:
    """Share of diagnosis reports whose most likely fault was the true one."""
    if "diag_top_fault" not in e.steps:
        return float("nan")
    pairs = [(r, t) for r, t in zip(e.steps["diag_top_fault"], e.truth["diag_true_fault"])
             if isinstance(r, str)]
    return float(np.mean([r == t for r, t in pairs])) if pairs else float("nan")


@register_metric("decision_latency_ms")
def decision_latency_ms(e: Episode) -> float:
    """Mean time inside the controller, simulator time excluded."""
    v = np.asarray(e.steps["latency_ms"], dtype=float)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


@register_metric("total_reward")
def total_reward(e: Episode) -> float:
    return float(np.nansum(np.asarray(e.steps["reward_total"], dtype=float)))


@register_metric("mission_grade")
def mission_grade(e: Episode) -> float:
    """Historical grader score. It is not a recovery measure."""
    if e.mission is None:
        return float("nan")
    from stratos.tasks import get_grader
    actions = [None, *e.actions]
    from stratos.contracts import ACTION_NAMES
    records = [
        {"step": t, "state": {k: float(v[t]) for k, v in e.truth.items() if v.dtype.kind in "fiu"},
         "action": None if a is None else ACTION_NAMES[a]}
        for t, a in enumerate(actions)
    ]
    return float(get_grader(e.mission)(records))


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def bootstrap_ci(values: Sequence[float], resamples: int = 10_000, seed: int = 0,
                 level: float = 0.95) -> Optional[List[float]]:
    """Percentile bootstrap interval of the mean. None with fewer than two values."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = np.concatenate([
        v[rng.integers(0, len(v), (min(1000, resamples - i), len(v)))].mean(axis=1)
        for i in range(0, resamples, 1000)
    ])
    tail = (1 - level) / 2
    return [float(q) for q in np.quantile(means, [tail, 1 - tail])]


def _stats(values: np.ndarray) -> Dict[str, Any]:
    v = values[np.isfinite(values)]
    if not len(v):
        return {"n": 0, "mean": None, "sd": None, "median": None, "ci95": None}
    return {"n": len(v), "mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
            "median": float(np.median(v)), "ci95": bootstrap_ci(v)}


def summarise(episodes: Sequence[Episode], metrics: Sequence[str],
              reference: Optional[str] = None) -> Dict[str, Any]:
    """
    Per-controller statistics, and differences from the reference on the same
    seeds. A metric that is undefined for an episode is left out of that metric
    and shows as a smaller n. An episode that ended in an error counts as not
    survived, and is listed in n_failed.

    n counts seeds. Cells of a benchmark reuse the same seeds, so their
    episodes are not independent: they are averaged per seed before the
    spread and the intervals are computed.
    """
    table: Dict[str, Dict[tuple, Dict[str, float]]] = {}
    for e in episodes:
        table.setdefault(e.controller, {})[e.seed, e.cell] = {m: METRICS[m](e) for m in metrics}

    def by_seed(rows: Mapping[tuple, float]) -> np.ndarray:
        groups: Dict[int, List[float]] = {}
        for (seed, _), value in rows.items():
            if np.isfinite(value):
                groups.setdefault(seed, []).append(value)
        return np.array([np.mean(groups[s]) for s in sorted(groups)], dtype=float)

    out: Dict[str, Any] = {}
    for name, rows in table.items():
        own = [e for e in episodes if e.controller == name]
        out[name] = {
            "episodes": len(own),
            "n_failed": sum(e.status != "completed" for e in own),
            "faults": outcome_counts([f for e in own for f in e.faults]),
            "metrics": {m: _stats(by_seed({k: r[m] for k, r in rows.items()})) for m in metrics},
        }
        if reference and reference in table and name != reference:
            base = table[reference]
            out[name]["versus"] = {"reference": reference, "metrics": {
                m: _stats(by_seed({k: rows[k][m] - base[k][m] for k in rows if k in base}))
                for m in metrics
            }}
    return out
