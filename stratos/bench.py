"""
Benchmark suites: fixed sets of run manifests.

radiation-grid-v1   4 radiation profiles x 2 physics presets x 30 held-out
                    seeds = 240 episodes per controller, at most 1,000 steps
                    each. Every controller meets the same scheduled faults.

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


SUITES: Dict[str, Callable[[], Dict[str, Dict[str, Any]]]] = {"radiation-grid-v1": _radiation_grid}


def manifests(suite: str, controllers: Sequence[ControllerSpec], workers: int = 1,
              episodes: Optional[int] = None) -> Iterator[Tuple[str, Manifest]]:
    """One manifest per cell. The no_action reference is always included."""
    if suite not in SUITES:
        raise ValueError(f"unknown suite {suite!r}; choose from {', '.join(SUITES)}")
    controllers = list(controllers)
    if all(c.id != REFERENCE for c in controllers):
        controllers.insert(0, ControllerSpec(spec=REFERENCE))
    for cell, settings in SUITES[suite]().items():
        settings = dict(settings)
        if episodes is not None:
            settings["seeds"] = {**settings["seeds"], "count": min(episodes, settings["seeds"]["count"])}
        yield cell, Manifest(name=f"{suite}-{cell}", controllers=controllers, reference=REFERENCE,
                             runtime={"workers": workers}, **settings)


def run_suite(suite: str, controllers: Sequence[ControllerSpec], out: "str | Path", workers: int = 1,
              episodes: Optional[int] = None, progress: Optional[Progress] = None) -> Dict[str, Any]:
    """
    Run every cell into out/<cell> and write out/summary.json. Cells that are
    already there are resumed, so the same command continues a stopped suite.
    ``episodes`` below 30 gives a trial run, marked as incomplete.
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


def summarise_suite(suite: str, runs: Dict[str, Run]) -> Dict[str, Any]:
    """Pool the cells: differences are paired per cell and seed, intervals resample seeds."""
    cells = SUITES[suite]()
    definition = hashlib.sha256(json.dumps(cells, sort_keys=True).encode()).hexdigest()[:16]
    pooled, metrics = [], None
    for cell, stored in runs.items():
        metrics = stored.meta["manifest"]["metrics"]
        for episode in stored.episodes():
            episode.cell = cell
            pooled.append(episode)
    any_run = next(iter(runs.values()))
    complete = set(runs) == set(cells) and all(
        r.meta["status"] == "completed" and r.meta["manifest"]["seeds"] == cells[c]["seeds"]
        for c, r in runs.items())
    return {
        "suite": suite, "suite_fingerprint": definition, "complete": complete,
        "provenance": any_run.meta["provenance"],
        "controllers": any_run.meta["controllers"],
        "pooled": summarise(pooled, metrics, REFERENCE),
        "cells": {c: json.loads((r.path / "results.json").read_text(encoding="utf-8"))["controllers"]
                  for c, r in runs.items()},
    }


_COLUMNS = (("recovery_rate", "Recovery", "{:.3f}"), ("steps_to_recovery", "Steps to recovery", "{:.1f}"),
            ("survival", "Survival", "{:.3f}"), ("min_battery", "Min battery", "{:.3f}"),
            ("unsafe_action_rate", "Unsafe actions", "{:.4f}"),
            ("decision_latency_ms", "Latency ms", "{:.3f}"))


def _cell(stats: Dict[str, Any], template: str) -> str:
    if stats["mean"] is None:
        return "n/a"
    text = template.format(stats["mean"])
    if stats["ci95"]:
        text += " [{}, {}]".format(*(template.format(v) for v in stats["ci95"]))
    return text


def markdown(summary: Dict[str, Any], tracks: Dict[str, Any]) -> str:
    """Result tables, telemetry and privileged controllers apart. Mean [95% interval]."""
    lines: List[str] = []
    for track in ("telemetry", "privileged"):
        names = [n for n in summary if tracks[n]["track"] == track]
        if not names:
            continue
        best_first = sorted(names, key=lambda n: -np.nan_to_num(summary[n]["metrics"]["recovery_rate"]["mean"] or 0))
        lines += [f"**{track.capitalize()} track**", "",
                  "| Controller | Episodes | " + " | ".join(c[1] for c in _COLUMNS) + " | Recovery vs no_action |",
                  "|---" * (len(_COLUMNS) + 3) + "|"]
        for n in best_first:
            s = summary[n]
            versus = s.get("versus")
            difference = _cell(versus["metrics"]["recovery_rate"], "{:+.3f}") if versus else "reference"
            failed = f" ({s['n_failed']} failed)" if s["n_failed"] else ""
            lines.append(f"| {n} | {s['episodes']}{failed} | "
                         + " | ".join(_cell(s["metrics"][k], t) for k, _, t in _COLUMNS)
                         + f" | {difference} |")
        lines.append("")
    return "\n".join(lines)
