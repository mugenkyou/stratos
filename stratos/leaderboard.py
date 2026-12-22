"""
Leaderboard entries: one YAML file per controller, checked against its logs.

make_submission()   builds an entry from a finished benchmark directory
check_entry()       validates the file on its own
score()             recomputes the entry from its logs, and re-simulates the
                    logged actions to prove the logs came from this simulator

An entry is "reported" until a maintainer has run the controller from public
code and sets "verified" with their name. Decision times cannot be checked, and
no log can prove that a controller did not look at hidden state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from stratos import bench
from stratos.controllers.base import Controller
from stratos.runner.execute import run_episode, verify_results
from stratos.runner.manifest import Manifest
from stratos.store import Run, StoreError

SHOWN = ("recovery_rate", "steps_to_recovery", "survival", "min_battery", "unsafe_action_rate",
         "diagnoses", "decision_latency_ms", "mission_score", "mission_grade")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Score(_Model):
    n: int = Field(ge=0)
    mean: Optional[float] = None
    ci95: Optional[List[float]] = None
    vs_no_action: Optional[float] = None
    vs_no_action_ci95: Optional[List[float]] = None


class Cell(_Model):
    episodes: int = Field(ge=1)
    failed: int = Field(ge=0)
    checksums: Dict[str, str]
    metrics: Dict[str, Score]


class Entry(_Model):
    name: str = Field(min_length=1, max_length=60)
    authors: List[str] = Field(min_length=1)
    description: str = ""
    suite: str
    suite_fingerprint: str
    track: Literal["telemetry", "privileged"]
    controller: Dict[str, Any]
    stratos: str
    commit: Optional[str] = None
    code: Optional[str] = None
    paper: Optional[str] = None
    logs: Optional[str] = None
    status: Literal["reported", "verified"] = "reported"
    verified_by: Optional[str] = None
    results: Dict[str, Cell]

    @field_validator("code", "paper", "logs")
    @classmethod
    def _link(cls, v):
        if v is not None and not v.startswith("https://"):
            raise ValueError("links must start with https://")
        return v

    @model_validator(mode="after")
    def _consistent(self):
        cells = bench.definition(self.suite)
        if self.suite_fingerprint != bench.fingerprint(self.suite):
            raise ValueError(f"made with another definition of {self.suite}")
        if set(self.results) != set(cells):
            raise ValueError(f"needs results for {', '.join(cells)}")
        for name, cell in self.results.items():
            if cell.episodes != cells[name]["seeds"]["count"]:
                raise ValueError(f"{name} needs {cells[name]['seeds']['count']} episodes, has {cell.episodes}")
        if (self.status == "verified") != bool(self.verified_by):
            raise ValueError("a verified entry, and only a verified one, names who verified it")
        return self


def load_entry(path: "str | Path") -> Entry:
    import yaml
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return Entry(**data)
    except (yaml.YAMLError, TypeError, ValidationError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _results(runs: Dict[str, Run], controller: str) -> Dict[str, Any]:
    out = {}
    for cell, table in bench.summarise_suite(_suite_of(runs), runs)["cells"].items():
        row = table[controller]
        versus = row.get("versus", {}).get("metrics", {})
        out[cell] = {
            "episodes": row["episodes"], "failed": row["n_failed"], "checksums": runs[cell].meta["checksums"],
            "metrics": {m: {"n": row["metrics"][m]["n"], "mean": row["metrics"][m]["mean"],
                            "ci95": row["metrics"][m]["ci95"],
                            "vs_no_action": versus.get(m, {}).get("mean"),
                            "vs_no_action_ci95": versus.get(m, {}).get("ci95")}
                        for m in SHOWN if m in row["metrics"]}}
    return out


def _suite_of(runs: Dict[str, Run]) -> str:
    for suite in bench.SUITES:
        if set(runs) == set(bench.definition(suite)):
            return suite
    raise ValueError(f"these runs are not a complete suite: {', '.join(runs) or 'nothing found'}")


def load_suite(directory: "str | Path") -> Dict[str, Run]:
    """The runs of a finished benchmark directory, with their settings and results checked."""
    runs = {p.parent.name: Run.load(p.parent) for p in sorted(Path(directory).glob("*/run.json"))}
    suite = _suite_of(runs)
    for cell, stored in runs.items():
        if not bench.is_official(suite, cell, stored):
            raise ValueError(f"{cell} is incomplete or does not use the settings of {suite}")
        changed = verify_results(stored)
        if changed:
            raise ValueError(f"{cell}: results.json does not match the logs for {', '.join(changed)}")
    return runs


def make_submission(directory: "str | Path", controller: str, name: str, authors: List[str],
                    **details: Any) -> Entry:
    """An entry for one controller of a finished benchmark directory."""
    runs = load_suite(directory)
    suite, first = _suite_of(runs), next(iter(runs.values()))
    known = first.meta["controllers"]
    if controller not in known:
        raise ValueError(f"no controller {controller!r} in these runs; choose from {', '.join(known)}")
    return Entry(
        name=name, authors=authors, suite=suite, suite_fingerprint=bench.fingerprint(suite),
        track=known[controller]["track"], controller=known[controller],
        stratos=first.meta["manifest"]["stratos"], commit=first.meta["provenance"]["git"].get("commit"),
        results=_results(runs, controller), **details)


def dump_entry(entry: Entry) -> str:
    import yaml
    return yaml.safe_dump(entry.model_dump(mode="json", exclude_none=True), sort_keys=False, allow_unicode=True)


class _Recorded(Controller):
    """Plays back logged actions."""

    def __init__(self, actions):
        self.actions = [int(a) for a in actions if a == a and a is not None]

    def act(self, obs, info):
        return self.actions[info["step"]]


def resimulate(stored: Run, controller: str, episodes: Optional[int] = None) -> List[str]:
    """
    Feed the logged actions to the simulator again and compare every public
    and hidden value. Returns the differences found; an empty list means the
    logs are what this simulator produces for these actions.
    """
    manifest = Manifest.of_run(stored.meta)
    spec = next(c for c in manifest.controllers if c.id == controller)
    done = [e for e in stored.meta["episodes"]
            if e["controller_id"] == controller and e["status"] == "completed"]
    problems = []
    for info in done[:episodes]:
        def part(frame, seed=info["seed"]):
            return frame[(frame["controller_id"] == controller) & (frame["seed"] == seed)]

        steps = part(stored.steps)
        _, frames = run_episode(manifest, spec, _Recorded(steps["action"]), info["seed"])
        for log, new, old in (("steps", frames["steps"], steps), ("audit", frames["audit"], part(stored.audit)),
                              ("faults", frames["faults"], part(stored.faults))):
            column = _difference(new, old)
            if column:
                problems.append(f"{info['episode_id']}: {log} differs in {column}")
    return problems


def _difference(new: pd.DataFrame, old: pd.DataFrame) -> Optional[str]:
    if len(new) != len(old):
        return f"length ({len(old)} logged, {len(new)} simulated)"
    for column in new.columns:
        if column in ("run_id", "latency_ms", "decision"):
            continue
        if column not in old:
            return column
        a, b = new[column].to_numpy(), old[column].to_numpy()
        numbers = pd.to_numeric(pd.Series(a), errors="coerce").notna().any()
        if numbers:
            a, b = (pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(float) for x in (a, b))
            # Other platforms may round the last digits differently.
            if not np.allclose(a, b, rtol=0, atol=1e-6, equal_nan=True):
                return column
        elif not pd.Series(a).isna().equals(pd.Series(b).isna()) or any(
                x != y for x, y in zip(a, b) if not pd.isna(x)):
            return column
    return None


def score(entry: Entry, directory: "str | Path", episodes: Optional[int] = None) -> List[str]:
    """
    Every way in which an entry differs from its logs. episodes limits how many
    episodes per track are simulated again; None checks all of them.
    """
    try:
        runs = load_suite(directory)
    except (ValueError, StoreError) as exc:
        return [str(exc)]
    first = next(iter(runs.values()))
    names = [n for n, c in first.meta["controllers"].items() if c == entry.controller]
    if not names:
        return ["the logs have no controller matching this entry"]
    controller, problems = names[0], []
    fresh = _results(runs, controller)
    for cell, claimed in entry.results.items():
        if claimed.checksums != fresh[cell]["checksums"]:
            problems.append(f"{cell}: checksums differ, so these are not the submitted logs")
        if claimed != Cell(**fresh[cell]):
            problems.append(f"{cell}: the claimed results do not follow from the logs")
        problems += [f"{cell}: {p}" for p in resimulate(runs[cell], controller, episodes)]
    return problems


def board(directory: "str | Path", track: str = "hard") -> str:
    """The leaderboard as Markdown. Telemetry and privileged entries are ranked apart."""
    entries = [load_entry(p) for p in sorted(Path(directory).glob("*.yaml"))]
    if not entries:
        return "No entries yet.\n"
    metric = "mission_score" if track in ("medium", "mission-easy") else "recovery_rate"

    def text(entry, name, template="{:.3f}"):
        s = entry.results[track].metrics.get(name)
        if s is None or s.mean is None:
            return "n/a"
        return template.format(s.mean) + (" [{}, {}]".format(*(template.format(v) for v in s.ci95)) if s.ci95 else "")

    label = "Mission score" if metric == "mission_score" else "Recovery rate"
    lines = []
    for kind in ("telemetry", "privileged"):
        ranked = sorted((e for e in entries if e.track == kind and track in e.results),
                        key=lambda e: -(e.results[track].metrics[metric].mean or 0.0))
        if not ranked:
            continue
        lines += [f"**{kind.capitalize()} entries, {track} track**", "",
                  f"| # | Entry | {label} | Difference from no_action | Survival | Unsafe actions | Status |",
                  "|---" * 7 + "|"]
        for i, e in enumerate(ranked, 1):
            s = e.results[track].metrics[metric]
            difference = "reference" if s.vs_no_action is None else "{:+.3f}".format(s.vs_no_action) + (
                " [{:+.3f}, {:+.3f}]".format(*s.vs_no_action_ci95) if s.vs_no_action_ci95 else "")
            name = f"[{e.name}]({e.code})" if e.code else e.name
            lines.append(f"| {i} | {name} | {text(e, metric)} | {difference} | {text(e, 'survival')} | "
                         f"{text(e, 'unsafe_action_rate', '{:.4f}')} | {e.status} |")
        lines.append("")
    return "\n".join(lines)
