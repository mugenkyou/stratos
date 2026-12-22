"""
STRATOS Lab API: configure, run, watch, compare, replay and export experiments.

Each experiment is `stratos run` in its own process, so the Lab, the command
line and the benchmark share one runner, and a controller that crashes or hangs
cannot take the server down. All state is on disk in the run directory.

A browser picks controllers by name from the list the operator configured. It
cannot send code, file paths or controller parameters.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import math
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from stratos import bench
from stratos.controllers import make_controller
from stratos.environment.custom_faults import CUSTOM_FAULTS
from stratos.environment.fault_injection import DEFAULT_PROFILE_SET, PROFILE_SETS, STATE_FAULTS
from stratos.environment.state_model import PHYSICS_PRESETS
from stratos.rewards import REWARDS
from stratos.runner import ControllerSpec, Manifest, cancel
from stratos.runner.execute import new_run_id
from stratos.runner.manifest import Engine, Scenario, Seeds
from stratos.store import Run, StoreError
from stratos.tasks import available_task_names

SENSORS = ("voltage", "current_draw", "battery_soc", "cpu_temperature", "power_temperature",
           "memory_integrity", "cpu_load")
FILES = ("run.json", "results.json", "steps.parquet", "audit.parquet", "faults.parquet")
METRICS = ["recovery_rate", "steps_to_recovery", "survival", "min_battery", "unsafe_action_rate",
           "diagnoses", "unnecessary_diagnoses", "decision_latency_ms", "mission_score", "mission_grade", "total_reward"]


@dataclass(frozen=True)
class Limits:
    """What one browser request may cost."""

    episodes: int = 200          # controllers x seeds
    max_steps: int = 5_000
    total_steps: int = 500_000
    queue: int = 4
    run_seconds: float = 1800.0
    workers: int = 2


class Experiment(BaseModel):
    """The manifest sections a browser may set. Controllers are ids, not specs."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field("lab", max_length=60)
    engine: Engine = Field(default_factory=Engine)
    scenario: Scenario = Field(default_factory=Scenario)
    reward: str = "v2"
    seeds: Seeds = Field(default_factory=lambda: Seeds(start=0, count=10))
    controllers: List[str] = Field(min_length=1, max_length=4)


@dataclass
class Job:
    run_id: str
    manifest: Manifest
    status: str = "queued"
    error: Optional[str] = None
    process: Optional[subprocess.Popen] = None
    stop: threading.Event = field(default_factory=threading.Event)


class Jobs:
    """Runs experiments one after another. shortcut: one at a time, add a pool for shared servers."""

    def __init__(self, runs: Path, limits: Limits) -> None:
        self.runs, self.limits = runs, limits
        self.jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._wake = threading.Condition()
        self._closed = False
        self._thread: Optional[threading.Thread] = None

    def submit(self, manifest: Manifest) -> str:
        with self._wake:
            if sum(j.status in ("queued", "running") for j in self.jobs.values()) >= self.limits.queue:
                raise HTTPException(429, "The queue is full. Wait for a run to finish or cancel one.")
            job = Job(new_run_id(manifest), manifest)
            self.jobs[job.run_id] = job
            while len(self.jobs) > 100:
                self.jobs.popitem(last=False)
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, daemon=True)
                self._thread.start()
            self._wake.notify()
        return job.run_id

    def cancel(self, run_id: str) -> None:
        job = self.jobs.get(run_id)
        if job is None or job.status not in ("queued", "running"):
            raise HTTPException(409, "This run is not active.")
        job.stop.set()
        if job.status == "queued":
            job.status = "cancelled"

    def close(self) -> None:
        with self._wake:
            self._closed = True
            self._wake.notify()
        for job in self.jobs.values():
            job.stop.set()
        if self._thread:
            self._thread.join(timeout=15)

    def _work(self) -> None:
        while True:
            with self._wake:
                job = next((j for j in self.jobs.values() if j.status == "queued"), None)
                if self._closed:
                    return
                if job is None:
                    self._wake.wait()
                    continue
                job.status = "running"
            try:
                self._execute(job)
            except Exception as exc:  # keep the queue alive whatever one run does
                job.status, job.error = "failed", f"{type(exc).__name__}: {exc}"

    def _execute(self, job: Job) -> None:
        folder = self.runs / job.run_id
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(job.manifest.model_dump_json(), encoding="utf-8")
            with open(Path(temporary) / "log.txt", "w+", encoding="utf-8", errors="replace") as log:
                job.process = subprocess.Popen(
                    [sys.executable, "-m", "stratos", "run", str(path), "--out", str(self.runs),
                     "--run-id", job.run_id],
                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                started = time.monotonic()
                asked, told = None, False
                while job.process.poll() is None:
                    late = time.monotonic() - started > self.limits.run_seconds
                    if job.stop.is_set() or late:
                        if asked is None:
                            asked = time.monotonic()
                            job.error = "The time limit was reached." if late else None
                        if not told and folder.exists():
                            cancel(folder)
                            told = True
                    if asked is not None and time.monotonic() - asked > 10:
                        _kill(job.process)    # a controller that never returns
                    time.sleep(0.1)
                log.seek(0)
                output = log.read()
        try:
            job.status = json.loads((folder / "run.json").read_text(encoding="utf-8"))["status"]
        except (OSError, ValueError, KeyError):
            job.status = "failed"
        if job.status == "running":    # killed before it could finish its files
            job.status = "cancelled" if job.stop.is_set() else "failed"
        if job.status == "failed":
            lines = [x for x in output.splitlines() if x.startswith("stratos: ")]
            job.error = lines[-1][len("stratos: "):][:500] if lines else job.error or "The run stopped unexpectedly."


def _kill(process: subprocess.Popen) -> None:
    """Kill the run and its workers."""
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True)
    else:
        process.kill()    # workers exit when their parent's pipe closes


def _clean(value: Any) -> Any:
    """JSON has no NaN."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value.item() if hasattr(value, "item") else value


def _columns(frame: pd.DataFrame, names: Dict[str, str]) -> Dict[str, List[Any]]:
    return {new: [_clean(v) for v in frame[old].tolist()] for old, new in names.items() if old in frame}


def episode_data(steps: pd.DataFrame, audit: Optional[pd.DataFrame], faults: Optional[pd.DataFrame],
                 info: Dict[str, Any]) -> Dict[str, Any]:
    """One stored episode as columns, for charts and the step inspector."""
    names = [str(c) for c in steps]
    rewards = {c: c for c in names if c.startswith("reward_")}
    diagnosis = {c: c[5:] for c in names if c.startswith("diag_")}
    called = steps["diag_top_fault"].notna().to_numpy()
    reports = steps[list(diagnosis)].rename(columns=diagnosis).to_dict("records")
    out = {
        "controller": info["controller_id"], "seed": info["seed"], "status": info["status"],
        "error": info["error"], "terminated": info["terminated"], "reason": info["reason"],
        "telemetry": _columns(steps, {f"obs_{n}": n for n in SENSORS}),
        "actions": [_clean(v) for v in steps["action_name"].astype(object).where(steps["action_name"].notna(), None)],
        "rewards": _columns(steps, rewards),
        "latency_ms": _columns(steps, {"latency_ms": "v"})["v"],
        "decisions": [_clean(v) for v in steps["decision"].astype(object).where(steps["decision"].notna(), None)],
        "diagnoses": {int(t): {k: _clean(v) for k, v in r.items()}
                      for t, r, c in zip(steps["t"], reports, called) if c},
        "truth": None, "faults": None,
    }
    if audit is not None and faults is not None:
        out["truth"] = _columns(audit, {n: n for n in ("battery_level", "temperature", "cpu_health",
                                                       "communication_health", *SENSORS)})
        keep = ["fault", "step", "severity", "outcome", "resolved_at", "steps_to_recovery"]
        out["faults"] = [{k: _clean(v) for k, v in row.items()} for row in faults[keep].to_dict("records")]
    return out


def lab_router(runs: Path, controllers: List[ControllerSpec], limits: Limits,
               enabled: bool = True) -> "tuple[APIRouter, Optional[Jobs]]":
    """The Lab routes. enabled=False leaves out everything that starts a run."""
    router = APIRouter(prefix="/api")
    jobs = Jobs(runs, limits) if enabled else None
    specs = {c.id: c for c in controllers}
    tracks = {c.id: make_controller(c.spec, **c.params).track for c in controllers}
    cache: Dict[tuple, Run] = {}

    def folder(run_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
            raise HTTPException(404, "invalid run id")
        return runs / run_id

    def load(run_id: str) -> Run:
        path = folder(run_id)
        try:
            key = (run_id, (path / "run.json").stat().st_mtime_ns)
            if key not in cache:
                loaded = Run.load(path)    # checks the checksums once
                while len(cache) >= 4:
                    cache.pop(next(iter(cache)))
                cache[key] = loaded
            return cache[key]
        except (StoreError, OSError) as exc:
            raise HTTPException(404, str(exc)) from None

    def state(run_id: str) -> Dict[str, Any]:
        path, job = folder(run_id), jobs.jobs.get(run_id) if jobs else None
        meta: Any = None
        with contextlib.suppress(OSError, ValueError):
            meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
        if job is None and meta is None:
            raise HTTPException(404, "no such run")
        manifest = job.manifest if job else Manifest.of_run(meta)
        total = len(manifest.controllers) * len(manifest.seed_list)
        status = job.status if job else meta["status"]
        if meta and meta["episodes"]:
            finished = [f"{e['controller_id']}-{e['seed']}" for e in meta["episodes"]]
        else:
            finished = [p.stem for p in sorted((path / "parts").glob("*.json"))]
        return {"run_id": run_id, "status": status, "error": job.error if job else None,
                "done": len(finished), "total": total, "finished": finished,
                "controllers": [c.id for c in manifest.controllers], "seeds": manifest.seed_list}

    @router.get("/options")
    def options() -> Dict[str, Any]:
        """Everything the configuration form offers."""
        cells = bench.definition(bench.DEFAULT_SUITE)
        return {
            "can_run": jobs is not None,
            "presets": list(PHYSICS_PRESETS), "rewards": list(REWARDS),
            "radiation": ["none", *PROFILE_SETS[DEFAULT_PROFILE_SET]],
            "faults": [*(f.value for f in STATE_FAULTS), *CUSTOM_FAULTS],
            "missions": list(available_task_names()),
            "controllers": [{"id": i, "track": t} for i, t in tracks.items()],
            "limits": asdict(limits),
            "tracks": {name: {"engine": c["engine"], "scenario": c["scenario"], "reward": c["reward"]}
                       for name, c in cells.items()},
        }

    @router.get("/runs/{run_id}/status")
    def run_status(run_id: str) -> Dict[str, Any]:
        return state(run_id)

    @router.get("/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request) -> StreamingResponse:
        """Progress as server-sent events until the run ends."""
        state(run_id)

        async def stream():
            last = None
            while not await request.is_disconnected():
                now = await asyncio.to_thread(state, run_id)
                if now != last:
                    yield f"data: {json.dumps(now)}\n\n"
                    last = now
                if now["status"] not in ("queued", "running"):
                    return
                await asyncio.sleep(0.3)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store"})

    @router.get("/runs/{run_id}/episode")
    def episode(run_id: str, controller: str, seed: int, audit: bool = False) -> Dict[str, Any]:
        """One finished episode, also while the rest of the run is still going."""
        current = state(run_id)
        if controller not in current["controllers"] or seed not in current["seeds"]:
            raise HTTPException(404, "no such episode")
        stem = folder(run_id) / "parts" / f"{controller}-{seed}"
        try:
            info = json.loads(Path(f"{stem}.json").read_text(encoding="utf-8"))
            frames = [pd.read_parquet(f"{stem}.{n}.parquet") for n in ("steps", "audit", "faults")]
        except (OSError, ValueError):    # joined into the final logs, or not finished yet
            stored = load(run_id)
            info = next((e for e in stored.meta["episodes"]
                         if (e["controller_id"], e["seed"]) == (controller, seed)), None)
            if info is None:
                raise HTTPException(404, "this episode has not finished") from None
            frames = [f[(f["controller_id"] == controller) & (f["seed"] == seed)]
                      for f in (stored.steps, stored.audit, stored.faults)]
        steps, hidden, faults = frames
        return episode_data(steps, hidden if audit else None, faults if audit else None, info)

    @router.get("/runs/{run_id}/files/{name}")
    def download(run_id: str, name: str) -> Any:
        path = folder(run_id)
        if name == "manifest.json":
            with contextlib.suppress(OSError, ValueError):
                meta = json.loads((path / "run.json").read_text(encoding="utf-8"))
                return meta["manifest"]
        elif name == "steps.csv":
            frame = load(run_id).steps
            return StreamingResponse(
                iter([frame.to_csv(index=False)]), media_type="text/csv",
                headers={"Content-Disposition": f'attachment; filename="{run_id}-steps.csv"'})
        elif name in FILES and (path / name).is_file():
            return FileResponse(path / name, filename=f"{run_id}-{name}")
        raise HTTPException(404, "no such file")

    if jobs is None:
        return router, None

    @router.post("/runs", status_code=202)
    def create(experiment: Experiment) -> Dict[str, str]:
        unknown = [c for c in experiment.controllers if c not in specs]
        if unknown:
            raise HTTPException(422, f"unknown controllers: {', '.join(unknown)}")
        steps = experiment.engine.max_steps
        episodes = len(experiment.controllers) * experiment.seeds.count
        if steps > limits.max_steps or episodes > limits.episodes or steps * episodes > limits.total_steps:
            raise HTTPException(422, f"Too large: at most {limits.episodes} episodes, {limits.max_steps} steps "
                                     f"each and {limits.total_steps} steps in total. Use the command line for more.")
        try:
            manifest = Manifest(
                name=experiment.name, engine=experiment.engine, scenario=experiment.scenario,
                reward=experiment.reward, seeds=experiment.seeds,
                controllers=[specs[c].model_dump() for c in experiment.controllers],
                reference=experiment.controllers[0], metrics=METRICS,
                runtime={"workers": limits.workers, "episode_timeout_s": limits.run_seconds})
        except ValidationError as exc:
            raise HTTPException(422, "; ".join(e["msg"] for e in exc.errors())) from None
        return {"run_id": jobs.submit(manifest)}

    @router.post("/runs/{run_id}/cancel", status_code=202)
    def stop(run_id: str) -> Dict[str, str]:
        jobs.cancel(run_id)
        return {"status": "cancelling"}

    return router, jobs

