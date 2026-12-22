"""Dashboard server: honest recovery, engine-driven faults and read-only replay."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from stratos.runner import Manifest, run
from stratos.server import dashboard
from stratos.server.dashboard import CommandError, ControllerSpec, Sandbox, create_app, replay_frames


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    path = tmp_path_factory.mktemp("runs")
    run(Manifest(engine={"max_steps": 80}, controllers=["heuristic"], seeds=[5], scenario={
        "radiation": "none", "injections": [{"step": 4, "fault": "MEMORY_CORRUPTION", "severity": 3}]}),
        path, run_id="r1")
    return path


def sandbox(name="no_action", **kw):
    return Sandbox([ControllerSpec(spec=name)], **kw)


def test_issuing_an_action_earns_no_recovery():
    """The old dashboard credited and healed a fault as soon as an action was sent."""
    s = sandbox()
    s.controller.act = lambda obs, info: "load_shedding"
    s.inject("MEMORY_CORRUPTION", 3)
    before = s.truth["memory_integrity"][-1]
    frames = [s.step() for _ in range(30)]
    assert frames[0]["truth"]["new_faults"][0]["fault"] == "MEMORY_CORRUPTION"
    assert s.recovered == 0 and len(s.open_faults) == 1
    assert s.truth["memory_integrity"][-1] < before


def test_recovery_is_reported_after_stable_telemetry():
    s = sandbox()
    s.controller.act = lambda obs, info: "memory_scrub" if info["step"] in (10, 11, 12) else 0
    s.inject("MEMORY_CORRUPTION", 1)
    reported = [f for f in (s.step() for _ in range(30)) if f["truth"]["recoveries"]]
    assert len(reported) == 1 and s.recovered == 1
    r = reported[0]["truth"]["recoveries"][0]
    assert r["resolved_at"] >= 11 and reported[0]["step"] == r["confirmed_at"] == r["resolved_at"] + 4


def test_sandbox_validates_commands():
    s = sandbox()
    for bad in (("GREMLIN", 1), ("SEU", 9), ("SEU", "x"), (None, 1), ("TELEMETRY_CORRUPTION", 1)):
        with pytest.raises(CommandError):
            s.inject(*bad)
    with pytest.raises(CommandError):
        s.reset(controller="ppo:/etc/passwd")
    with pytest.raises(CommandError):
        s.set_profile("supernova")


def test_controller_error_is_shown():
    s = sandbox()

    def fail(obs, info):
        raise OSError("model file missing")
    s.controller.act = fail
    assert s.step()["reason"] == "controller error: OSError"


def test_episode_restarts_with_a_new_seed():
    s = sandbox(max_steps=3)
    frames = [s.step() for _ in range(4)]
    assert frames[2]["truncated"] and frames[3]["reset"] and frames[3]["episode"] == 2


def test_replay_is_read_only(runs):
    before = {p.name: p.read_bytes() for p in (runs / "r1").iterdir()}
    client = TestClient(create_app(runs=runs, sandbox=False))
    with client.websocket_connect("/ws/replay/r1/heuristic/5") as ws:
        first = ws.receive_json()
        assert first["mode"] == "replay" and first["truth"] is None
        for command in ("inject_fault", "reset", "step", "set_profile", "heal", None):
            ws.send_json({"action": command, "fault_type": "SEU"})
            while "error" not in (reply := ws.receive_json()):
                pass
            assert "read-only" in reply["error"]
        ws.send_json({"action": "pause"})
        ws.send_json({"action": "seek", "step": 80})
        while (reply := ws.receive_json()).get("step") != 80:
            pass
        assert reply["truncated"]
    assert before == {p.name: p.read_bytes() for p in (runs / "r1").iterdir()}


def test_read_only_server_has_no_sandbox(runs):
    client = TestClient(create_app(runs=runs, sandbox=False))
    assert client.get("/api/status").json()["sandbox"] is False
    with client.websocket_connect("/ws") as ws:
        assert "error" in ws.receive_json()


def test_replay_audit_shows_verified_recovery(runs):
    frames = replay_frames(dashboard.Run.load(runs / "r1"), "heuristic", 5, audit=True)
    assert len(frames) == 81
    assert [f["step"] for f in frames if f["truth"]["new_faults"]] == [4]
    assert frames[4]["truth"]["flags"]["memory"]


def test_sandbox_socket(runs):
    app = create_app(["no_action", "heuristic"], runs=runs)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        assert ws.receive_json()["mode"] == "sandbox"
        ws.send_json({"action": "pause"})
        ws.send_json({"action": "inject_fault", "fault_type": "LATCH_UP", "severity": 2})
        ws.send_json({"action": "step"})
        while not (frame := ws.receive_json())["truth"]["new_faults"]:
            pass
        assert frame["truth"]["new_faults"][0]["severity"] == 2
        ws.send_json({"action": "reset", "controller": "heuristic", "profile": "storm"})
        while not (frame := ws.receive_json()).get("reset"):
            pass
        assert (frame["controller"], frame["radiation_profile"]) == ("heuristic", "storm")
        ws.send_text("not json")
        while "error" not in (frame := ws.receive_json()):
            pass


def test_other_sites_cannot_connect(runs):
    with TestClient(create_app(runs=runs)) as client:
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}):
                pass
        with client.websocket_connect("/ws", headers={"origin": "http://testserver"}) as ws:
            ws.receive_json()


@pytest.mark.parametrize("run_id", ["..", "..%2F..%2Fsecret", "missing"])
def test_run_ids_cannot_leave_the_runs_directory(runs, run_id):
    assert TestClient(create_app(runs=runs, sandbox=False)).get(f"/api/runs/{run_id}").status_code == 404


def test_run_listing(runs):
    client = TestClient(create_app(runs=runs, sandbox=False))
    assert [r["run_id"] for r in client.get("/api/runs").json()] == ["r1"]
    assert client.get("/api/runs/r1").json()["meta"]["status"] == "completed"


def test_pages_never_mutate_during_replay():
    """Every state-changing command in the pages goes through sendSandbox()."""
    source = Path(__file__).parents[1] / "visualization/frontend/src"
    for path in source.rglob("*.ts"):
        for call in re.findall(r"\.send\(\{\s*action:\s*([^,}]+)", path.read_text(encoding="utf-8")):
            assert not re.search(r"reset|inject|profile|step", call), f"{path.name}: {call}"
