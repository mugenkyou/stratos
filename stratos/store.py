"""
Run storage and replay.

A run directory holds
  run.json        manifest as executed, versions, hardware, checksums
  steps.parquet   public log: observations, actions, rewards, diagnosis replies
  audit.parquet   hidden truth: simulator state and fault flags
  faults.parquet  hidden truth: every fault event and when it recovered
  results.json    metrics computed from the three logs

steps.parquet never contains hidden state. Nothing here needs the simulator.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List

import numpy as np
import pandas as pd

from stratos.metrics import Episode

SCHEMA_VERSION = 1
LOGS = ("steps.parquet", "audit.parquet", "faults.parquet")


class StoreError(ValueError):
    """A run directory is missing, incomplete, altered or from another schema."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: Any) -> None:
    """Replace the file in one step, so a crash cannot leave half of it."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


@dataclass
class Run:
    path: Path
    meta: Dict[str, Any]
    steps: pd.DataFrame
    audit: pd.DataFrame
    faults: pd.DataFrame

    @classmethod
    def load(cls, path: "str | Path", verify: bool = True) -> "Run":
        path = Path(path)
        try:
            meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StoreError(f"{path} is not a run directory: {exc}") from exc
        if meta.get("schema_version") != SCHEMA_VERSION:
            raise StoreError(f"{path} uses schema {meta.get('schema_version')}, "
                             f"this version reads {SCHEMA_VERSION}")
        for name in LOGS:
            if not (path / name).exists():
                raise StoreError(f"{path} has no {name}; the run did not finish writing")
            if verify and sha256(path / name) != meta["checksums"].get(name):
                raise StoreError(f"{name} does not match its checksum: the log was changed after the run")
        return cls(path, meta, *(pd.read_parquet(path / name) for name in LOGS))

    def episodes(self) -> List[Episode]:
        """Every episode, failed ones included."""
        keys = ["controller_id", "seed"]
        steps = {k: g for k, g in self.steps.groupby(keys, sort=False)}
        audit = {k: g for k, g in self.audit.groupby(keys, sort=False)}
        faults: Dict[tuple, list] = {}
        for row in self.faults.astype(object).where(self.faults.notna(), None).to_dict("records"):
            faults.setdefault((row["controller_id"], row["seed"]), []).append(row)
        out = []
        for info in self.meta["episodes"]:
            key = (info["controller_id"], info["seed"])
            if key not in steps:    # failed before its first step
                continue
            out.append(Episode(
                controller=key[0], seed=key[1],
                steps={str(c): steps[key][c].to_numpy() for c in steps[key]},
                truth={str(c): audit[key][c].to_numpy() for c in audit[key]},
                faults=faults.get(key, []), terminated=info["terminated"], status=info["status"],
                reason=info["reason"], max_steps=info["max_steps"],
                mission=self.meta["manifest"]["scenario"]["mission"],
            ))
        return out

    def replay(self, controller: str, seed: int, audit: bool = False) -> Iterator[Dict[str, Any]]:
        """
        Yield one recorded episode step by step. Neither the controller nor the
        simulator runs. audit=True adds the hidden truth under "truth" and the
        fault events that started at each step under "faults".
        """
        def rows(frame):
            part = frame[(frame["controller_id"] == controller) & (frame["seed"] == seed)]
            return part.astype(object).where(part.notna(), None).to_dict("records")

        steps = rows(self.steps)
        if not steps:
            raise StoreError(f"No episode for controller {controller!r} with seed {seed}")
        truth, events = (rows(self.audit), rows(self.faults)) if audit else ([], [])
        for i, row in enumerate(steps):
            frame = {k: v.item() if isinstance(v, np.generic) else v for k, v in row.items()}
            if audit:
                frame["truth"] = truth[i]
                frame["faults"] = [e for e in events if e["step"] == row["t"]]
            yield frame

    def export_csv(self, directory: "str | Path", audit: bool = False) -> List[Path]:
        """Write the logs as CSV. The hidden truth is only written with audit=True."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        frames = {"steps": self.steps, **({"audit": self.audit, "faults": self.faults} if audit else {})}
        paths = []
        for name, frame in frames.items():
            paths.append(directory / f"{name}.csv")
            frame.to_csv(paths[-1], index=False)
        return paths
