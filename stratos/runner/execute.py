"""
Runs a manifest. The CLI, the Lab and the benchmark all call run().

Each finished episode is written to disk at once, so a stopped run keeps its
results and resume=True only runs what is missing.
"""

from __future__ import annotations

import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, ContextManager, Dict, List, Optional, Tuple

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from stratos.contracts import ACTION_NAMES, OBS_V1, validate_action
from stratos.controllers import Controller, make_controller
from stratos.environment.diagnosis import FAULT_CLASSES
from stratos.metrics import recovery_of, summarise
from stratos.plugins import load_plugins
from stratos.runner.manifest import ControllerSpec, Manifest
from stratos.runner.scenario import build_env
from stratos.store import LOGS, SCHEMA_VERSION, Run, StoreError, sha256, write_json

FAULT_COLUMNS = ("run_id", "controller_id", "episode_id", "seed", "event_id", "fault", "step",
                 "subsystem", "severity", "magnitude", "outcome", "impact", "resolved_at", "confirmed_at",
                 "steps_to_recovery")
_PACKAGES = ("numpy", "pandas", "gymnasium", "pydantic", "stable-baselines3", "torch",
             "causal-learn", "transformers", "openenv-core")
_CANCEL = "CANCEL"
Progress = Callable[[int, int, Dict[str, Any]], None]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _diagnosis_columns(report: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    report = report or {}
    probabilities = report.get("fault_probabilities", {})
    return {
        **{f"diag_{k}": report.get(k)
           for k in ("top_fault", "subsystem", "temperature", "trend", "confidence")},
        **{f"diag_p_{c}": probabilities.get(c) for c in FAULT_CLASSES},
    }


def run_episode(manifest: Manifest, spec: ControllerSpec, controller: Controller, seed: int,
                run_id: str = "", cancelled: Callable[[], bool] = lambda: False,
                ) -> Tuple[Dict[str, Any], Dict[str, pd.DataFrame]]:
    """
    One episode: (summary, {"steps", "audit", "faults"}).

    A telemetry controller receives obs_v1, the step number and its own
    diagnosis replies. It never receives the reward, which is computed from
    hidden state. An exception or an invalid action ends the episode with
    status "error"; nothing is retried or replaced by a default action.
    """
    episode_id = f"{spec.id}-{seed}"
    key = {"run_id": run_id, "controller_id": spec.id, "episode_id": episode_id, "seed": seed}
    privileged = controller.track == "privileged"
    env = build_env(manifest, seed)
    steps, audit, faults = [], [], []
    status, error = "completed", None
    info: Dict[str, Any] = {}
    terminated = truncated = False
    diagnosis = None
    started = time.perf_counter()

    obs, _ = env.reset(seed=seed)
    t = 0

    def public_row(**values):
        row = {**key, "t": t, **{f"obs_{n}": float(v) for n, v in zip(OBS_V1.names, obs)},
               "action": None, "action_name": None, **_diagnosis_columns(None),
               "reward_total": None, "terminated": terminated, "truncated": truncated,
               "latency_ms": None, "decision": None}
        steps.append({**row, **values})

    def audit_row(**values):
        audit.append({**key, "t": t, **env.core.true_observation(), "diag_true_fault": None,
                      "diag_corrupted": None, "decision": None, **values})

    try:
        controller.reset(seed)
        while not (terminated or truncated):
            if cancelled():
                status = "cancelled"
                break
            # shortcut: checked between steps, so a call that never returns is
            # not interrupted. Controllers need their own request timeout.
            if time.perf_counter() - started > manifest.runtime.episode_timeout_s:
                status = "timeout"
                break
            seen: Dict[str, Any] = {"step": t, "diagnosis": diagnosis}
            view = obs.copy()
            if privileged:
                view, seen["state"] = env.privileged_observation(), env.core.state
            begin = time.perf_counter()
            action = validate_action(controller.act(view, seen))
            latency = (time.perf_counter() - begin) * 1000.0
            decision = json.dumps(controller.decision, default=str) if controller.decision else None

            before = (obs, env.core.true_observation())
            next_obs, reward, terminated, truncated, info = env.step(action)
            diagnosis = info["diagnosis"]
            truth = (env.core.last_diagnosis or {}).get("truth", {})
            public_row(
                action=int(action), action_name=ACTION_NAMES[action], **_diagnosis_columns(diagnosis),
                reward_total=float(reward), latency_ms=latency,
                **{k: float(v) for k, v in info.items()
                   if k.startswith("reward_") and k != "reward_version"},
                # A privileged controller's reasoning may quote hidden state.
                decision=None if privileged else decision,
            )
            audit.append({**key, "t": t, **before[1], "diag_true_fault": truth.get("fault"),
                          "diag_corrupted": ",".join(truth.get("corrupted", [])) if truth else None,
                          "decision": decision if privileged else None})
            obs, t = next_obs, t + 1
    except Exception as exc:  # user code can raise anything; the episode records it
        status, error = "error", f"{type(exc).__name__}: {exc}"[:500]
    public_row()
    audit_row()

    truth_columns = {k: [row[k] for row in audit] for k in audit[0] if k not in key}
    for step in range(1, t + 1):
        for e in env.core.events_at(step):
            faults.append({**key, "event_id": f"{episode_id}-{e.event_id}", "fault": e.fault_type.value,
                           "step": step, "subsystem": e.subsystem, "severity": e.severity_level,
                           "magnitude": float(e.magnitude),
                           **recovery_of(e.fault_type.value, step, truth_columns)})
    injector = env.core.injector
    if terminated and injector is not None and injector.schedule is not None:
        for planned in injector.schedule.events:
            if t < planned.step <= env.max_steps:
                name = planned.fault_type.value
                faults.append({**key, "event_id": f"{episode_id}-{planned.step:05d}-{name}",
                               "fault": name, "step": planned.step, "severity": planned.severity,
                               "subsystem": None, "outcome": "not_reached"})
    summary = {
        "controller_id": spec.id, "seed": seed, "episode_id": episode_id, "status": status,
        "error": error, "steps": t, "max_steps": env.max_steps, "terminated": bool(terminated),
        "truncated": bool(truncated), "reason": info.get("failure_reason", "") or "",
        "wall_s": round(time.perf_counter() - started, 3),
    }
    return summary, {"steps": pd.DataFrame(steps), "audit": pd.DataFrame(audit),
                     "faults": pd.DataFrame(faults, columns=list(FAULT_COLUMNS))}


# ---------------------------------------------------------------------------
# Workers
# ---------------------------------------------------------------------------

_cache: Dict[str, Controller] = {}


def _worker_init() -> None:
    """One torch thread per worker, so N workers do not start N x cores threads."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def worker_pool(workers: int) -> "ContextManager[Optional[ProcessPoolExecutor]]":
    """Processes for run(). Share one between runs: starting it takes seconds."""
    return ProcessPoolExecutor(workers, initializer=_worker_init) if workers > 1 else nullcontext()


def _run_part(manifest_json: str, index: int, seed: int, directory: str, run_id: str) -> Dict[str, Any]:
    """Run one episode and write its part files. The .json is last and marks it complete."""
    manifest = Manifest.model_validate_json(manifest_json)
    spec, folder = manifest.controllers[index], Path(directory)
    cache_key = f"{run_id}/{spec.id}"
    if cache_key not in _cache:
        _cache.clear()    # a worker keeps one model in memory
        _cache[cache_key] = make_controller(spec.spec, **spec.params)
    summary, frames = run_episode(manifest, spec, _cache[cache_key], seed, run_id,
                                  cancelled=(folder / _CANCEL).exists)
    if summary["status"] != "cancelled":
        stem = folder / "parts" / summary["episode_id"]
        for name, frame in frames.items():
            frame.to_parquet(f"{stem}.{name}.parquet", index=False)
        write_json(Path(f"{stem}.json"), summary)
    return summary


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def _git() -> Dict[str, Any]:
    """Commit of the source checkout, or nothing for an installed package."""
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return {}
    try:
        def git(*args):
            return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                                  timeout=10, check=True).stdout.strip()
        return {"commit": git("rev-parse", "HEAD"), "modified": bool(git("status", "--porcelain", "-uno"))}
    except (OSError, subprocess.SubprocessError):
        return {}


def _provenance() -> Dict[str, Any]:
    """Versions and hardware. No user, host or path names."""
    packages = {}
    for name in _PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return {"git": _git(), "plugins": load_plugins(), "python": platform.python_version(), "packages": packages,
            "hardware": {"system": platform.system(), "machine": platform.machine(),
                         "processor": platform.processor(), "cpus": os.cpu_count()}}


def cancel(directory: "str | Path") -> None:
    """Ask a run to stop after the current step. Finished episodes are kept."""
    (Path(directory) / _CANCEL).touch()


def new_run_id(manifest: Manifest) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", manifest.name).strip("-").lower()[:40] or "run"
    return f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{slug}-{secrets.token_hex(3)}"


def run(manifest: Manifest, out: "str | Path" = "runs", *, resume: "str | Path | None" = None,
        progress: Optional[Progress] = None, run_id: Optional[str] = None,
        pool: Optional[ProcessPoolExecutor] = None) -> Run:
    """
    Execute every controller on every seed and return the stored run.

    resume names an existing run directory with the same settings; its finished
    episodes are kept and the rest are run. pool, from worker_pool(), lets
    several runs share their processes.
    """
    if resume is not None:
        directory = Path(resume)
        try:
            meta = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise StoreError(f"Cannot resume {directory}: {exc}") from exc
        if meta["fingerprint"] != manifest.fingerprint:
            raise StoreError("Cannot resume with different settings: start a new run instead")
        if meta["status"] == "completed":
            return Run.load(directory)
        (directory / _CANCEL).unlink(missing_ok=True)
        run_id = meta["run_id"]
    else:
        run_id = run_id or new_run_id(manifest)
        directory = Path(out) / run_id
        directory.mkdir(parents=True, exist_ok=False)
        meta = {"schema_version": SCHEMA_VERSION, "run_id": run_id, "created": _now()}
    parts = directory / "parts"
    parts.mkdir(exist_ok=True)

    # Build every controller once, so a bad checkpoint fails before any episode.
    controllers = {}
    for spec in manifest.controllers:
        controller = make_controller(spec.spec, **spec.params)
        controllers[spec.id] = {**controller.describe(), "spec": spec.spec}
        if manifest.runtime.workers == 1:
            _cache[f"{run_id}/{spec.id}"] = controller
    meta.update(status="running", fingerprint=manifest.fingerprint,
                manifest=manifest.model_dump(mode="json"), controllers=controllers,
                physics=asdict(manifest.engine.resolved()), provenance=_provenance(), checksums={}, episodes=[])
    write_json(directory / "run.json", meta)

    wanted = [(i, s) for i in range(len(manifest.controllers)) for s in manifest.seed_list]
    todo = [(i, s) for i, s in wanted if not (parts / f"{manifest.controllers[i].id}-{s}.json").exists()]
    done, total = len(wanted) - len(todo), len(wanted)
    text = manifest.model_dump_json()

    def report(summary):
        nonlocal done
        done += summary["status"] != "cancelled"
        if progress:
            progress(done, total, summary)

    try:
        if manifest.runtime.workers == 1:
            for i, seed in todo:
                if (directory / _CANCEL).exists():
                    break
                report(_run_part(text, i, seed, str(directory), run_id))
        elif todo:
            workers: Any = nullcontext(pool) if pool else worker_pool(manifest.runtime.workers)
            with workers as active:
                futures = [active.submit(_run_part, text, i, s, str(directory), run_id) for i, s in todo]
                try:
                    for future in as_completed(futures):
                        if not future.cancelled():
                            report(future.result())
                        if (directory / _CANCEL).exists():
                            for waiting in futures:
                                waiting.cancel()
                except BaseException:
                    cancel(directory)
                    for waiting in futures:
                        waiting.cancel()
                    raise
    except KeyboardInterrupt:
        cancel(directory)
    finally:
        for spec in manifest.controllers:
            _cache.pop(f"{run_id}/{spec.id}", None)
    return _finish(directory, meta, manifest, wanted)


def _finish(directory: Path, meta: Dict[str, Any], manifest: Manifest, wanted: list) -> Run:
    """Join the parts, write checksums and results, and drop the parts when complete."""
    parts = directory / "parts"
    stems = [f"{manifest.controllers[i].id}-{seed}" for i, seed in wanted]
    stems = [s for s in stems if (parts / f"{s}.json").exists()]
    if not stems:
        meta["status"] = "cancelled"
        write_json(directory / "run.json", meta)
        raise StoreError(f"The run stopped before any episode finished: {directory}")
    for log in LOGS:
        tables = [pq.read_table(parts / f"{s}.{log}") for s in stems]
        # "permissive" gives a column that is empty in one episode its type from the others
        pq.write_table(pa.concat_tables(tables, promote_options="permissive"), directory / log)
    meta["episodes"] = [json.loads((parts / f"{s}.json").read_text(encoding="utf-8")) for s in stems]
    meta["checksums"] = {log: sha256(directory / log) for log in LOGS}
    complete = len(stems) == len(wanted)
    meta["status"] = "completed" if complete else "partial"
    meta["finished"] = _now()
    write_json(directory / "run.json", meta)
    result = Run.load(directory, verify=False)
    write_json(directory / "results.json", results_of(result))
    if complete:
        shutil.rmtree(parts)
        (directory / _CANCEL).unlink(missing_ok=True)
    return result


def results_of(stored: Run) -> Dict[str, Any]:
    """The contents of results.json, recomputed from the logs."""
    m = stored.meta["manifest"]
    return {
        "schema_version": SCHEMA_VERSION, "run_id": stored.meta["run_id"],
        "status": stored.meta["status"], "fingerprint": stored.meta["fingerprint"],
        "controllers": {
            name: {"track": stored.meta["controllers"][name]["track"], **summary}
            for name, summary in summarise(stored.episodes(), m["metrics"], m["reference"]).items()
        },
    }


def verify_results(stored: Run) -> List[str]:
    """Names of controllers whose stored results differ from a recomputation."""
    path = stored.path / "results.json"
    try:
        claimed = json.loads(path.read_text(encoding="utf-8"))["controllers"]
    except (OSError, json.JSONDecodeError, KeyError) as exc:
        raise StoreError(f"{path} is missing or damaged: {exc}") from exc
    fresh = json.loads(json.dumps(results_of(stored)))["controllers"]
    return sorted(n for n in claimed.keys() | fresh.keys() if claimed.get(n) != fresh.get(n))
