"""STRATOS Lab API: the whole workflow, limits, and what a browser may not do."""

import json
import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from stratos.runner import verify_results
from stratos.server.dashboard import create_app
from stratos.server.lab import Limits
from stratos.store import Run

EXPERIMENT = {
    "name": "Battery fault", "engine": {"preset": "default_v1", "max_steps": 60},
    "scenario": {"radiation": "none", "diagnosis_noise": 0.1, "initial": {"battery": 0.7},
                 "injections": [{"step": 5, "fault": "MEMORY_CORRUPTION", "severity": 3}]},
    "seeds": {"start": 3, "count": 2}, "controllers": ["no_action", "heuristic"],
}


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(["no_action", "heuristic", "rule_privileged"], tmp_path / "runs",
                               limits=Limits(workers=1))) as c:
        yield c


def wait(client, run_id, until=("completed", "partial", "cancelled", "failed"), seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        status = client.get(f"/api/runs/{run_id}/status").json()
        if status["status"] in until:
            return status
        time.sleep(0.1)
    raise AssertionError(f"still {status}")


def test_configure_run_compare_replay_export(client, tmp_path):
    run_id = client.post("/api/runs", json=EXPERIMENT).json()["run_id"]
    status = wait(client, run_id)
    assert (status["status"], status["done"], status["total"]) == ("completed", 4, 4)

    details = client.get(f"/api/runs/{run_id}").json()
    difference = details["results"]["controllers"]["heuristic"]["versus"]
    assert difference["reference"] == "no_action" and difference["metrics"]["survival"]["n"] == 2
    assert details["meta"]["manifest"]["scenario"]["initial"]["battery"] == 0.7

    stored = Run.load(tmp_path / "runs" / run_id)
    assert verify_results(stored) == []
    query = {"controller": "heuristic", "seed": 3}
    public = client.get(f"/api/runs/{run_id}/episode", params=query).json()
    assert public["truth"] is None and public["faults"] is None
    own = stored.steps[(stored.steps.controller_id == "heuristic") & (stored.steps.seed == 3)]
    assert public["telemetry"]["battery_soc"] == own["obs_battery_soc"].tolist()
    hidden = client.get(f"/api/runs/{run_id}/episode", params={**query, "audit": True}).json()
    assert hidden["faults"][0]["fault"] == "MEMORY_CORRUPTION" and hidden["faults"][0]["step"] == 5
    assert len(hidden["truth"]["battery_level"]) == 61

    assert client.get(f"/api/runs/{run_id}/files/steps.csv").text.startswith("run_id,")
    assert client.get(f"/api/runs/{run_id}/files/manifest.json").json()["engine"]["max_steps"] == 60
    assert client.get(f"/api/runs/{run_id}/files/steps.parquet").content[:4] == b"PAR1"


def test_events_end_with_the_final_status(client):
    run_id = client.post("/api/runs", json={**EXPERIMENT, "seeds": {"start": 0, "count": 1}}).json()["run_id"]
    with client.stream("GET", f"/api/runs/{run_id}/events") as response:
        events = [json.loads(x[6:]) for x in response.iter_lines() if x.startswith("data: ")]
    assert events[-1]["status"] == "completed" and events[-1]["done"] == 2


def test_cancel_keeps_finished_episodes_or_reports_cancelled(client):
    big = {**EXPERIMENT, "engine": {"max_steps": 5000}, "seeds": {"start": 0, "count": 50}}
    run_id = client.post("/api/runs", json=big).json()["run_id"]
    second = client.post("/api/runs", json=EXPERIMENT).json()["run_id"]
    assert client.post(f"/api/runs/{second}/cancel").status_code == 202
    assert client.get(f"/api/runs/{second}/status").json()["status"] == "cancelled"
    end = time.monotonic() + 40
    while client.get(f"/api/runs/{run_id}/status").json()["done"] < 1 and time.monotonic() < end:
        time.sleep(0.1)
    client.post(f"/api/runs/{run_id}/cancel")
    status = wait(client, run_id)
    assert status["status"] == "partial" and 1 <= status["done"] < 100
    assert client.post(f"/api/runs/{run_id}/cancel").status_code == 409


@pytest.mark.parametrize("change", [
    {"controllers": ["ppo:/etc/passwd"]}, {"controllers": ["random"]}, {"controllers": []},
    {"engine": {"max_steps": 6000}}, {"seeds": {"start": 0, "count": 150}},
    {"scenario": {"radiation": "supernova"}}, {"scenario": {"initial": {"battery": 0.01}}},
    {"scenario": {"injections": [{"step": 1, "fault": "GREMLIN"}]}},
    {"reward": "v9"}, {"controllers": ["heuristic", "heuristic"]}, {"runtime": {"workers": 64}},
    {"out": "C:/"},
])
def test_invalid_experiments_are_refused_before_they_start(client, change):
    response = client.post("/api/runs", json={**EXPERIMENT, **change})
    assert response.status_code == 422 and response.json()["detail"]
    assert client.get("/api/runs").json() == []


def test_queue_is_limited(tmp_path):
    with TestClient(create_app(["no_action"], tmp_path, limits=Limits(queue=1, workers=1))) as c:
        body = {**EXPERIMENT, "controllers": ["no_action"]}
        assert c.post("/api/runs", json=body).status_code == 202
        assert c.post("/api/runs", json=body).status_code == 429


def test_other_sites_and_large_bodies_are_refused(client):
    assert client.post("/api/runs", json=EXPERIMENT, headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/runs", content=b"x" * 70_000).status_code == 413


def test_host_header_is_checked(tmp_path):
    with TestClient(create_app(["no_action"], tmp_path, allowed_hosts=["localhost"])) as c:
        assert c.get("/api/status").status_code == 400
        assert c.get("/api/status", headers={"Host": "localhost"}).status_code == 200


@pytest.mark.parametrize("path", [
    "/api/runs/..%2F..%2Fsecret/status", "/api/runs/nothing/status", "/api/runs/nothing/episode?controller=a&seed=1",
    "/api/runs/nothing/files/run.json", "/api/runs/nothing/files/..%2F..%2Fpyproject.toml",
])
def test_paths_outside_the_runs_are_not_served(client, path):
    assert client.get(path).status_code == 404


def test_read_only_server_starts_nothing(tmp_path):
    with TestClient(create_app(["no_action"], tmp_path, sandbox=False)) as c:
        assert c.get("/api/options").json()["can_run"] is False
        assert c.post("/api/runs", json=EXPERIMENT).status_code == 405


def test_a_controller_that_hangs_is_stopped(tmp_path, monkeypatch):
    """The run is a separate process, so the server can end it."""
    plugin = tmp_path / "hang_plugin.py"
    hanging = tmp_path / "hanging"
    plugin.write_text("import pathlib, time, stratos as st\nSTRATOS_CONTRACT = 'obs_v1/action_v1'\n"
                      "@st.register_controller('hang')\nclass Hang(st.Controller):\n"
                      f"    def act(self, obs, info):\n        pathlib.Path({str(hanging)!r}).touch()\n"
                      "        time.sleep(600)\n", encoding="utf-8")
    from stratos import plugins
    from stratos.controllers.base import _REGISTRY
    monkeypatch.setenv(plugins.VARIABLE, "")
    try:
        plugins.add_plugin_file(plugin)
        with TestClient(create_app(["hang", "no_action"], tmp_path / "runs",
                                   limits=(limits := Limits(workers=1)))) as c:
            c.app.state.sandbox.running = False
            run_id = c.post("/api/runs", json={**EXPERIMENT, "controllers": ["hang"]}).json()["run_id"]
            end = time.monotonic() + 60
            while not hanging.exists() and time.monotonic() < end:
                time.sleep(0.1)
            object.__setattr__(limits, "run_seconds", 0)    # now it is late, however slowly it started
            status = wait(c, run_id)
            assert status["status"] == "failed" and "time limit" in status["error"]
            assert c.get("/api/status").status_code == 200
    finally:
        _REGISTRY.pop("hang", None)
        plugins._loaded.pop(plugin.name, None)


def test_a_run_that_hangs_before_it_creates_its_folder_is_stopped(tmp_path, monkeypatch):
    real = subprocess.Popen
    monkeypatch.setattr("stratos.server.lab.subprocess.Popen", lambda command, **kw: real(
        [sys.executable, "-c", "import time; time.sleep(600)"] if "stratos" in command else command, **kw))
    with TestClient(create_app(["no_action", "heuristic"], tmp_path, limits=Limits(run_seconds=0.1, workers=1))) as c:
        c.app.state.sandbox.running = False
        run_id = c.post("/api/runs", json=EXPERIMENT).json()["run_id"]
        assert wait(c, run_id)["status"] == "failed"


def test_options_describe_the_form(client):
    options = client.get("/api/options").json()
    assert options["can_run"] and options["tracks"]["hard"]["scenario"]["concurrent"] == [1, 4]
    assert {"id": "rule_privileged", "track": "privileged"} in options["controllers"]
