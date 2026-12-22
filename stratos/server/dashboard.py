"""
STRATOS Lab server: experiments (stratos.server.lab), the 3D view, the analysis
and decision pages, and their data.

Two sources feed the live pages:

  sandbox   /ws                                        one live simulation. The
            operator can inject faults, change the radiation, reset and pause.
  replay    /ws/replay/{run}/{controller}/{seed}       a stored run. Read-only:
            the simulator is not involved, so nothing can change a result.

Nothing here repairs the spacecraft. The only things that change its state are
the simulator, injected faults and the controller's actions, and a recovery is
reported only after telemetry has stayed in range (see stratos.metrics).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from stratos import __version__
from stratos.api import parse_controller
from stratos.contracts import ACTION_NAMES, OBS_V1, validate_action
from stratos.controllers import make_controller
from stratos.environment.actions import ActionType
from stratos.environment.fault_injection import FaultInjector, FaultType, RadiationProfile, get_profile
from stratos.metrics import RECOVERY_RULES, recovery_of
from stratos.runner import ControllerSpec, Manifest, build_env
from stratos.server.lab import Limits, lab_router
from stratos.store import Run, StoreError

STATIC = Path(__file__).with_name("static")
SENSORS = OBS_V1.names[:7]
FLAGS = {"seu": "seu_flag", "latchup": "latchup_flag", "thermal": "thermal_fault_flag",
         "memory": "memory_fault_flag", "power": "power_fault_flag"}
TICKS_PER_SECOND = 2.0
DEV_ORIGIN = "localhost:5173"
LOOPBACK = ("127.0.0.1", "localhost", "::1")
MAX_BODY = 64_000    # bytes
_VIEW_COMMANDS = ("pause", "resume", "set_speed", "seek")


class CommandError(ValueError):
    """A client command that cannot be carried out."""


def _speed(value: Any) -> float:
    try:
        return min(max(float(value), 0.25), 16.0)
    except (TypeError, ValueError):
        raise CommandError("speed must be a number") from None


def _uncertainty(decision: Mapping[str, Any], report: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """What the controller believes, or the last diagnosis it received. None if neither."""
    belief = decision.get("belief")
    if isinstance(belief, Mapping):
        return {k: belief.get(k) for k in ("fault", "severity", "confidence")}
    if report:
        return {"fault": report["top_fault"], "confidence": report["confidence"]}
    return None


class Sandbox:
    """One live episode at a time, shown to every connected client."""

    def __init__(self, controllers: List[ControllerSpec], max_steps: int = 1000,
                 preset: str = "default_v1", seed: int = 0) -> None:
        self.specs = {c.id: c for c in controllers}
        self.max_steps, self.preset, self.seed = max_steps, preset, seed
        self.running, self.speed, self.episode = True, 1.0, 0
        self.profile, self.controller_id = "none", controllers[0].id
        self.reset()

    def reset(self, profile: Optional[str] = None, controller: Optional[str] = None) -> Dict[str, Any]:
        profile, controller = profile or self.profile, controller or self.controller_id
        if controller not in self.specs:
            raise CommandError(f"unknown controller {controller!r}")
        try:
            manifest = Manifest(
                engine={"preset": self.preset, "max_steps": self.max_steps},
                scenario={"radiation": profile, "schedule": "state_dependent"},
                controllers=[self.specs[controller]],
            )
        except ValueError:
            raise CommandError(f"unknown radiation profile {profile!r}") from None
        if self.episode == 0 or controller != self.controller_id:
            spec = self.specs[controller]
            self.controller = make_controller(spec.spec, **spec.params)
        self.profile, self.controller_id = profile, controller
        self.episode += 1
        seed = self.seed + self.episode - 1
        self.env = build_env(manifest, seed)
        self.obs, _ = self.env.reset(seed=seed)
        self.controller.reset(seed)
        self.diagnosis: Optional[Dict[str, Any]] = None
        self.total_reward, self.recovered = 0.0, 0
        self.ended = False
        self.truth: Dict[str, List[float]] = {v: [] for rules in RECOVERY_RULES.values() for v, *_ in rules}
        self.open_faults: List[tuple] = []
        self._record_truth()
        return {**self._frame(), "reset": True}

    @property
    def injector(self) -> FaultInjector:
        injector = self.env.core.injector
        assert injector is not None    # build_env always adds one
        return injector

    def _record_truth(self) -> None:
        state = self.env.core.true_observation()
        for name, values in self.truth.items():
            values.append(state[name])

    def step(self) -> Dict[str, Any]:
        """The controller decides, the simulator advances, recoveries are checked."""
        if self.ended:
            return self.reset()
        env, t = self.env, self.env.core.step_count
        seen: Dict[str, Any] = {"step": t, "diagnosis": self.diagnosis}
        view = self.obs.copy()
        if self.controller.track == "privileged":
            view, seen["state"] = env.privileged_observation(), env.core.state
        error = None
        try:
            action = validate_action(self.controller.act(view, seen))
        except Exception as exc:  # user code: show the failure and keep the page alive
            action, error = 0, type(exc).__name__
        self.obs, reward, terminated, truncated, info = env.step(action)
        self.diagnosis = info["diagnosis"]
        self.total_reward += reward
        self.ended = terminated or truncated
        self._record_truth()

        fired = env.core.events_at(t + 1)
        self.open_faults += [(e.fault_type.value, t + 1) for e in fired]
        recoveries, still_open = [], []
        for fault, step in self.open_faults:
            result = recovery_of(fault, step, self.truth)
            if result["confirmed_at"] is None:
                still_open.append((fault, step))
            elif result["outcome"] == "recovered":
                recoveries.append({"fault": fault, "step": step, **result})
        self.open_faults = still_open
        self.recovered += len(recoveries)

        decision = dict(self.controller.decision or {})
        frame = self._frame()
        frame.update(
            action=ACTION_NAMES[action], action_name=ActionType(action).name, action_id=int(action),
            reward=float(reward), terminated=terminated, truncated=truncated,
            end_reason=info["failure_reason"] if self.ended else "",
            reason=f"controller error: {error}" if error else str(decision.get("reason") or self.controller_id),
            uncertainty=_uncertainty(decision, self.diagnosis), diagnosis=self.diagnosis,
        )
        frame["truth"].update(
            new_faults=[{"fault": e.fault_type.value, "step": e.step, "severity": e.severity_level} for e in fired],
            recoveries=recoveries)
        return frame

    def _frame(self) -> Dict[str, Any]:
        state = self.env.core.state
        return {
            "mode": "sandbox", "step": self.env.core.step_count, "episode": self.episode,
            "controller": self.controller_id, "track": self.controller.track,
            "telemetry": {n: float(v) for n, v in zip(SENSORS, self.obs)},
            "total_reward": self.total_reward, "reward": 0.0, "reason": "",
            "action": None, "action_name": None, "action_id": None, "uncertainty": None,
            "diagnosis": None, "terminated": False, "truncated": False,
            "radiation_profile": self.profile, "radiation_intensity": self.env.radiation_intensity,
            # Shown to the operator, never to a telemetry controller.
            "truth": {
                "flags": {k: bool(getattr(state, f)) for k, f in FLAGS.items()},
                "probabilities": self.injector.compute_probabilities(state),
                "recovered": self.recovered, "open": len(self.open_faults),
                "new_faults": [], "recoveries": [],
            },
        }

    def inject(self, fault: Any, severity: Any = 1) -> None:
        try:
            self.injector.force(FaultType(str(fault)), int(severity))
        except (TypeError, ValueError) as exc:
            raise CommandError(str(exc)) from None

    def set_profile(self, profile: Any) -> None:
        try:
            chosen = RadiationProfile.quiet() if profile == "none" else get_profile(str(profile))
        except (KeyError, ValueError):
            raise CommandError(f"unknown radiation profile {profile!r}") from None
        self.env.set_profile(chosen)
        self.profile = str(profile)


def replay_frames(run: Run, controller: str, seed: int, audit: bool = False) -> List[Dict[str, Any]]:
    """
    A stored episode as dashboard frames. Without audit the hidden truth is
    absent and frame["truth"] is None.
    """
    rows = list(run.replay(controller, seed, audit=audit))
    info = next(e for e in run.meta["episodes"] if (e["controller_id"], e["seed"]) == (controller, seed))
    faults = run.faults[(run.faults["controller_id"] == controller) & (run.faults["seed"] == seed)]
    confirmed: Dict[int, list] = {}
    if audit:
        for e in faults[faults["outcome"] == "recovered"].to_dict("records"):
            confirmed.setdefault(int(e["confirmed_at"]), []).append(
                {"fault": e["fault"], "step": int(e["step"]), "steps_to_recovery": int(e["steps_to_recovery"])})
    scenario = run.meta["manifest"]["scenario"]
    radiation = scenario["radiation"] if isinstance(scenario["radiation"], str) else "custom"
    frames, total, recovered = [], 0.0, 0
    for t, row in enumerate(rows):
        # Frame t shows the telemetry after the action that led to it.
        previous = rows[t - 1] if t else None
        action = None if previous is None else int(previous["action"])
        reward = 0.0 if previous is None else previous["reward_total"]
        total += reward
        decision = json.loads(previous["decision"]) if previous and previous["decision"] else {}
        report = None
        if previous and previous["diag_top_fault"]:
            report = {k: previous[f"diag_{k}"]
                      for k in ("top_fault", "subsystem", "temperature", "trend", "confidence")}
        last = t == len(rows) - 1
        frame = {
            "mode": "replay", "step": t, "episode": seed, "controller": controller,
            "track": run.meta["controllers"][controller]["track"],
            "telemetry": {n: row[f"obs_{n}"] for n in SENSORS},
            "total_reward": total, "reward": reward,
            "action": None if action is None else ACTION_NAMES[action],
            "action_name": None if action is None else ActionType(action).name, "action_id": action,
            "reason": str(decision.get("reason") or controller) if previous else "",
            "uncertainty": _uncertainty(decision, report), "diagnosis": report,
            "terminated": last and info["terminated"], "truncated": last and info["truncated"],
            "end_reason": info["reason"] if last else "",
            "radiation_profile": radiation, "radiation_intensity": None, "truth": None,
        }
        if audit:
            new = confirmed.get(t, [])
            recovered += len(new)
            frame["truth"] = {
                "flags": {k: bool(row["truth"][f]) for k, f in FLAGS.items()}, "probabilities": None,
                "recovered": recovered, "open": None,
                "new_faults": [{"fault": e["fault"], "step": e["step"], "severity": e["severity"]}
                               for e in row["faults"]],
                "recoveries": new,
            }
        frames.append(frame)
    return frames


def create_app(controllers: Optional[List[str]] = None, runs: "str | Path" = "runs",
               sandbox: bool = True, limits: Limits = Limits(),
               allowed_hosts: Optional[List[str]] = None, **options: Any) -> FastAPI:
    """
    controllers    specs offered in the sandbox and the Lab, as [ID=]NAME[:PATH].
                   Browsers choose from this list only, so a page cannot make the
                   server load an arbitrary file.
    runs           directory with stored runs
    sandbox        False serves stored runs only: no live simulation, no new runs
    limits         size of the experiments a browser may start
    allowed_hosts  accepted Host headers; stops other sites from reaching a
                   local server through DNS tricks
    """
    runs_dir = Path(runs)
    names = controllers or ["heuristic", "no_action", "random", "heuristic_v1", "rule_privileged"]
    specs = [parse_controller(c) for c in names]
    live: Any = Sandbox(specs, **options) if sandbox else None    # every use follows a check
    router, jobs = lab_router(runs_dir, specs, limits, enabled=sandbox)
    clients: set[WebSocket] = set()
    lock = asyncio.Lock()

    async def broadcast(frame: Dict[str, Any]) -> None:
        for client in list(clients):
            try:
                await client.send_json(frame)
            except (RuntimeError, WebSocketDisconnect):
                clients.discard(client)

    async def loop() -> None:
        while True:
            await asyncio.sleep(1.0 / (TICKS_PER_SECOND * live.speed))
            if live.running and clients:
                async with lock:    # a slow model holds the simulation, not the server
                    frame = await asyncio.to_thread(live.step)
                await broadcast(frame)

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(loop()) if live else None
        yield
        if task:
            task.cancel()
        if jobs:
            await asyncio.to_thread(jobs.close)

    app = FastAPI(title="STRATOS dashboard", version=__version__, lifespan=lifespan)

    def same_site(headers: Mapping[str, str]) -> bool:
        """Browsers send Origin. Other sites must not drive this server."""
        origin = headers.get("origin")
        return not origin or urlsplit(origin).netloc in (headers.get("host"), DEV_ORIGIN)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if request.method not in ("GET", "HEAD"):
            if not same_site(request.headers):
                return JSONResponse({"detail": "requests from other sites are refused"}, 403)
            if int(request.headers.get("content-length") or 0) > MAX_BODY or (
                    "transfer-encoding" in request.headers):
                return JSONResponse({"detail": "the request is too large"}, 413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    if allowed_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)

    def load(run_id: str) -> Run:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
            raise StoreError("invalid run id")
        return Run.load(runs_dir / run_id)

    @app.get("/api/status")
    def status() -> Dict[str, Any]:
        return {"version": __version__, "sandbox": live is not None,
                "controllers": list(live.specs) if live else [],
                "faults": list(RECOVERY_RULES)}

    @app.get("/api/runs")
    def list_runs() -> List[Dict[str, Any]]:
        found = []
        for path in sorted(runs_dir.glob("*/run.json"), reverse=True):
            with contextlib.suppress(OSError, ValueError, KeyError):
                meta = json.loads(path.read_text(encoding="utf-8"))
                found.append({"run_id": path.parent.name, "name": meta["manifest"]["name"],
                              "status": meta["status"], "created": meta["created"],
                              "controllers": list(meta["controllers"]), "episodes": len(meta["episodes"])})
        return found

    @app.get("/api/runs/{run_id}")
    def run_details(run_id: str) -> Dict[str, Any]:
        try:
            run = load(run_id)
            return {"meta": run.meta, "results": json.loads((run.path / "results.json").read_text("utf-8"))}
        except (StoreError, OSError) as exc:
            raise HTTPException(404, str(exc)) from None

    async def accept(ws: WebSocket) -> bool:
        if not same_site(ws.headers):
            await ws.close(code=1008)
            return False
        await ws.accept()
        return True

    async def handle(message: Any) -> Optional[Dict[str, Any]]:
        """Carry out one sandbox command. Returns a frame to broadcast, or None."""
        if not isinstance(message, dict):
            raise CommandError("expected a JSON object")
        command = message.get("action")
        if command == "pause":
            live.running = False
        elif command == "resume":
            live.running = True
        elif command == "set_speed":
            live.speed = _speed(message.get("speed"))
        elif command == "inject_fault":
            async with lock:
                live.inject(message.get("fault_type"), message.get("severity", 1))
        elif command == "set_profile":
            async with lock:
                live.set_profile(message.get("profile"))
        elif command == "step":
            async with lock:
                return await asyncio.to_thread(live.step)
        elif command == "reset":
            async with lock:
                return await asyncio.to_thread(live.reset, message.get("profile"), message.get("controller"))
        else:
            raise CommandError(f"unknown command {command!r}")
        return None

    @app.websocket("/ws")
    async def sandbox_socket(ws: WebSocket) -> None:
        if not await accept(ws):
            return
        if live is None:
            await ws.send_json({"error": "The sandbox is off. Open a stored run instead."})
            await ws.close()
            return
        async with lock:
            frame = live._frame()
        await ws.send_json(frame)
        clients.add(ws)
        try:
            while True:
                try:
                    changed = await handle(await ws.receive_json())
                    if changed:
                        await broadcast(changed)
                except (CommandError, json.JSONDecodeError) as exc:
                    await ws.send_json({"error": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(ws)

    @app.websocket("/ws/replay/{run_id}/{controller}/{seed}")
    async def replay_socket(ws: WebSocket, run_id: str, controller: str, seed: int, audit: bool = False) -> None:
        if not await accept(ws):
            return
        try:
            frames = await asyncio.to_thread(lambda: replay_frames(load(run_id), controller, seed, audit))
        except (StoreError, StopIteration, RuntimeError) as exc:
            await ws.send_json({"error": str(exc) or "no such episode"})
            await ws.close()
            return
        position, speed, running = 0, 1.0, True
        receiver = asyncio.create_task(ws.receive_json())
        try:
            while True:
                if running and position < len(frames):
                    await ws.send_json({**frames[position], "frames": len(frames)})
                    position += 1
                waiting = 1.0 / (TICKS_PER_SECOND * speed) if running and position < len(frames) else None
                done, _ = await asyncio.wait({receiver}, timeout=waiting)
                if not done:
                    continue
                try:
                    message = receiver.result()
                    command = message.get("action") if isinstance(message, dict) else None
                    if command not in _VIEW_COMMANDS:
                        raise CommandError("This is a stored run: it is read-only.")
                    if command == "set_speed":
                        speed = _speed(message.get("speed"))
                    elif command == "seek":
                        target = message.get("step")
                        if not isinstance(target, int) or not 0 <= target < len(frames):
                            raise CommandError(f"step must be 0 to {len(frames) - 1}")
                        position = target + 1
                        await ws.send_json({**frames[target], "frames": len(frames)})
                    else:
                        running = command == "resume"
                except (CommandError, json.JSONDecodeError) as exc:
                    await ws.send_json({"error": str(exc)})
                receiver = asyncio.create_task(ws.receive_json())
        except WebSocketDisconnect:
            pass
        finally:
            receiver.cancel()

    app.include_router(router)
    if STATIC.is_dir():
        app.mount("/", StaticFiles(directory=STATIC, html=True))
    else:
        @app.get("/")
        def not_built() -> Dict[str, str]:
            return {"status": "The API is running. Build the pages with: "
                              "cd visualization/frontend && npm ci && npm run build"}
    app.state.sandbox = live
    return app


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Serve STRATOS Lab and the dashboard")
    parser.add_argument("--host", default="127.0.0.1",
                        help="there is no login: only use another address on a network you trust")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--runs", default="runs", help="directory with stored runs")
    parser.add_argument("--controller", action="append", dest="controllers", metavar="[ID=]NAME[:PATH]",
                        help="controller offered in the Lab and the sandbox; repeat for more")
    parser.add_argument("--read-only", action="store_true", help="stored runs only, no sandbox")
    args = parser.parse_args(argv)
    import uvicorn
    hosts = ["127.0.0.1", "localhost", "[::1]"] if args.host in LOOPBACK else None
    print(f"STRATOS Lab: http://localhost:{args.port}/lab.html", flush=True)
    uvicorn.run(create_app(args.controllers, args.runs, sandbox=not args.read_only, allowed_hosts=hosts),
                host=args.host, port=args.port)


if __name__ == "__main__":
    main()
