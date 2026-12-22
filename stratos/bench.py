"""
Benchmark suites: fixed sets of run manifests.

stratos-bench-1.0   tracks Easy, Medium, Hard, Storm and Holdout, a sweep of
                    the diagnosis noise, and the two other historical missions.
                    Each track has its own table; Hard is the main ranking.
radiation-grid-v1   4 radiation profiles x 2 physics presets x 30 held-out
                    seeds = 240 episodes per controller, pooled into one table.

A published suite never changes. A different definition gets a new name; the
fingerprint in the summary shows which definition was run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from stratos.metrics import summarise
from stratos.runner.execute import Progress, run, worker_pool
from stratos.runner.manifest import ControllerSpec, Manifest
from stratos.store import Run, write_json

HELD_OUT_SEEDS = {"start": 1000, "count": 30}    # never used for training or tuning
REFERENCE = "no_action"


def _radiation_grid() -> Dict[str, Dict[str, Any]]:
    return {
        f"{profile}-{preset}": {
            "engine": {"preset": preset, "max_steps": 1000, "profile_set": "rebalanced_v2"},
            "scenario": {"radiation": profile, "schedule": "external"},
            "reward": "v2", "seeds": HELD_OUT_SEEDS,
        }
        for preset in ("default_v1", "classic_v1") for profile in ("low", "medium", "high", "storm")
    }


_BENCH_METRICS = ("recovery_rate", "steps_to_recovery", "survival", "min_battery", "unsafe_action_rate",
                  "diagnoses", "unnecessary_diagnoses", "diagnosis_accuracy", "decision_latency_ms",
                  "mission_score", "mission_grade", "total_reward")


def _bench_1_0() -> Dict[str, Dict[str, Any]]:
    def cell(max_steps=300, count=100, **scenario):
        return {"engine": {"preset": "default_v1", "max_steps": max_steps, "profile_set": "rebalanced_v2"},
                "scenario": {"diagnosis_noise": 0.20, "diagnosis_model": "damage_v2", **scenario}, "reward": "v2",
                "seeds": {"start": 1000, "count": count}, "metrics": list(_BENCH_METRICS)}

    paper = {"radiation": [0.1, 0.5], "concurrent": [1, 4], "random_start": True}
    return {
        "easy": cell(track="easy", radiation=[0.02, 0.1], concurrent=[1, 1]),
        # 50 steps; the mission fixes its own length and starting state
        "medium": cell(max_steps=50, track="medium", mission="medium"),
        "hard": cell(track="hard", **paper),
        "storm": cell(max_steps=1000, count=30, track="storm", radiation="storm"),
        "holdout": cell(track="holdout", **{**paper, "concurrent": [1, 2]},
                        fault_types=["LATCH_UP", "POWER_FAULT"]),
        **{f"noise-{int(100 * n):02d}": cell(track="noise", **{**paper, "diagnosis_noise": n})
           for n in (0.0, 0.10, 0.30, 0.40)},
        "mission-easy": cell(max_steps=30, track="mission", mission="easy"),
        "mission-hard": cell(max_steps=120, track="mission", mission="hard"),
    }


SUITES: Dict[str, Callable[[], Dict[str, Dict[str, Any]]]] = {
    "stratos-bench-1.0": _bench_1_0, "radiation-grid-v1": _radiation_grid,
}
DEFAULT_SUITE = "stratos-bench-1.0"
POOLED = {"radiation-grid-v1"}                               # cells may be averaged
REFERENCES = {"stratos-bench-1.0": (REFERENCE, "heuristic")}    # always run


def definition(suite: str) -> Dict[str, Dict[str, Any]]:
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose from {', '.join(SUITES)}")
    return SUITES[suite]()


def fingerprint(suite: str) -> str:
    return hashlib.sha256(json.dumps(definition(suite), sort_keys=True).encode()).hexdigest()[:16]


def manifests(suite: str, controllers: Sequence[ControllerSpec], workers: int = 1,
              episodes: Optional[int] = None) -> Iterator[Tuple[str, Manifest]]:
    """One manifest per cell. The reference controllers are always included."""
    cells = definition(suite)
    controllers = list(controllers)
    needed = [r for r in REFERENCES.get(suite, (REFERENCE,)) if all(c.id != r for c in controllers)]
    controllers = [ControllerSpec(spec=r) for r in needed] + controllers
    for cell, settings in cells.items():
        settings = dict(settings)
        if suite == "radiation-grid-v1":    # published before this setting existed
            settings["scenario"] = {**settings["scenario"], "diagnosis_model": "flags_v1"}
        if episodes is not None:
            settings["seeds"] = {**settings["seeds"], "count": min(episodes, settings["seeds"]["count"])}
        yield cell, Manifest(name=f"{suite}-{cell}", controllers=controllers, reference=REFERENCE,
                             runtime={"workers": workers}, **settings)


def run_suite(suite: str, controllers: Sequence[ControllerSpec], out: "str | Path", workers: int = 1,
              episodes: Optional[int] = None, progress: Optional[Progress] = None) -> Dict[str, Any]:
    """
    Run every cell into out/<cell> and write out/summary.json. Cells that are
    already there are resumed, so the same command continues a stopped suite.
    ``episodes`` below the suite's own count gives a trial run, marked as
    incomplete.
    """
    out = Path(out)
    runs: Dict[str, Run] = {}
    with worker_pool(workers) as pool:
        for cell, manifest in manifests(suite, controllers, workers, episodes):
            existing = out / cell
            runs[cell] = run(manifest, out, run_id=cell, progress=progress, pool=pool,
                             resume=existing if (existing / "run.json").exists() else None)
    summary = summarise_suite(suite, runs)
    write_json(out / "summary.json", summary)
    return summary


def is_official(suite: str, cell: str, stored: Run) -> bool:
    """True when a stored run is complete and uses the suite's exact settings."""
    executed = Manifest.of_run(stored.meta)
    ran = executed.model_dump(mode="json")
    expected = dict(manifests(suite, executed.controllers))[cell].model_dump(mode="json")
    ignored = ("name", "runtime", "stratos")
    return stored.meta["status"] == "completed" and all(
        ran[k] == v for k, v in expected.items() if k not in ignored)


def summarise_suite(suite: str, runs: Dict[str, Run]) -> Dict[str, Any]:
    """
    Statistics per cell. For a pooled suite also over all cells: differences
    are then paired per cell and seed, and intervals resample seeds.
    """
    cells = definition(suite)
    pooled: List[Any] = []
    metrics: List[str] = []
    tables: Dict[str, Any] = {}
    for cell, stored in runs.items():
        metrics = stored.meta["manifest"]["metrics"]
        tables[cell] = json.loads((stored.path / "results.json").read_text(encoding="utf-8"))["controllers"]
        episodes = stored.episodes()
        if "heuristic" in REFERENCES.get(suite, ()):
            for name, row in summarise(episodes, metrics, "heuristic").items():
                if "versus" in row:
                    tables[cell][name]["versus_heuristic"] = row["versus"]
        if suite in POOLED:
            for episode in episodes:
                episode.cell = cell
            pooled += episodes
    first = next(iter(runs.values()))
    return {
        "suite": suite, "suite_fingerprint": fingerprint(suite),
        "complete": set(runs) == set(cells) and all(is_official(suite, c, r) for c, r in runs.items()),
        "provenance": first.meta["provenance"], "controllers": first.meta["controllers"],
        **({"pooled": summarise(pooled, metrics, REFERENCE)} if suite in POOLED else {}),
        "cells": tables,
    }


_COLUMNS = (("recovery_rate", "Recovery", "{:.3f}"), ("steps_to_recovery", "Steps to recovery", "{:.1f}"),
            ("survival", "Survival", "{:.3f}"), ("min_battery", "Min battery", "{:.3f}"),
            ("unsafe_action_rate", "Unsafe actions", "{:.4f}"),
            ("decision_latency_ms", "Latency ms", "{:.3f}"))
_GRADE = ("mission_score", "Mission score", "{:.3f}")
_HISTORICAL = ("mission_grade", "Historical grade", "{:.3f}")


def _cell(stats: Dict[str, Any], template: str) -> str:
    if stats["mean"] is None:
        return "n/a"
    text = template.format(stats["mean"])
    if stats["ci95"]:
        text += " [{}, {}]".format(*(template.format(v) for v in stats["ci95"]))
    return text


def markdown(summary: Dict[str, Any], tracks: Dict[str, Any]) -> str:
    """
    Result tables, telemetry and privileged controllers apart. Mean [95%
    interval]. A mission without fault events has no recovery rate and is
    ordered by its score: the historical grade, or 0 for a lost spacecraft.
    """
    lines: List[str] = []
    rows = list(summary.values())
    graded = any(r["metrics"].get("mission_score", {}).get("mean") is not None for r in rows)
    recovers = any(r["metrics"]["recovery_rate"]["mean"] is not None for r in rows
                   if "recovery_rate" in r["metrics"])
    key = "recovery_rate" if recovers or not graded else "mission_score"
    columns = [c for c in (*_COLUMNS, *([_GRADE, _HISTORICAL] if graded else []))
               if all(c[0] in r["metrics"] for r in rows)]
    if not recovers and graded:
        columns = [_GRADE, *(c for c in columns if c[0] not in ("recovery_rate", "steps_to_recovery", "mission_score"))]
    label = "Score" if key == "mission_score" else "Recovery"
    for track in ("telemetry", "privileged"):
        names = [n for n in summary if tracks[n]["track"] == track]
        if not names:
            continue

        def order(n):
            mean = summary[n]["metrics"].get(key, {}).get("mean")
            return -mean if mean is not None else np.inf

        lines += [f"**{track.capitalize()} track**", "",
                  "| Controller | Episodes | " + " | ".join(c[1] for c in columns) + f" | {label} vs no_action |",
                  "|---" * (len(columns) + 3) + "|"]
        for n in sorted(names, key=order):
            s = summary[n]
            versus = s.get("versus")
            difference = (_cell(versus["metrics"][key], "{:+.3f}") if versus and key in versus["metrics"]
                          else "reference" if n == REFERENCE else "n/a")
            failed = f" ({s['n_failed']} failed)" if s["n_failed"] else ""
            lines.append(f"| {n} | {s['episodes']}{failed} | "
                         + " | ".join(_cell(s["metrics"][k], t) for k, _, t in columns)
                         + f" | {difference} |")
        lines.append("")
    return "\n".join(lines)


def report(summary: Dict[str, Any]) -> str:
    """All tables of a suite summary."""
    if "pooled" in summary:
        return markdown(summary["pooled"], summary["controllers"])
    return "\n".join(f"## {cell}\n\n{markdown(table, summary['controllers'])}"
                     for cell, table in summary["cells"].items())
