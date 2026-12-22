"""The central runner: manifest, pairing, logs, recovery, resume and replay."""

import json

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from stratos.contracts import OBS_V1
from stratos.controllers import Controller, make_controller, register_controller
from stratos.metrics import METRICS, Episode, recovery_of
from stratos.runner import Manifest, build_env, cancel, run, run_episode, verify_results
from stratos.store import Run, StoreError


def manifest(**kw):
    base = dict(engine={"max_steps": 60}, scenario={"radiation": "storm"},
                seeds={"start": 0, "count": 2}, controllers=["no_action", "random"],
                reference="no_action")
    return Manifest(**{**base, **kw})


class Scripted(Controller):
    """Plays a fixed list of actions, then does nothing."""

    def __init__(self, actions=(), track="telemetry"):
        self.script, self.track, self.seen = list(actions), track, []

    def act(self, obs, info):
        self.seen.append((obs, dict(info)))
        return self.script[info["step"]] if info["step"] < len(self.script) else 0


def episode(m, controller, seed=0):
    return run_episode(m, m.controllers[0], controller, seed)


# --- manifest ---------------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"typo": 1},
    {"engine": {"max_stepz": 5}},
    {"engine": {"preset": "easy_mode"}},
    {"engine": {"max_steps": 0}},
    {"scenario": {"radiation": "extreme"}},
    {"scenario": {"radiation": [0.1, 0.5]}},
    {"scenario": {"fault_types": ["GREMLIN"]}},
    {"scenario": {"concurrent": [0, 2]}},
    {"scenario": {"schedule": "state_dependent", "concurrent": [1, 2]}},
    {"scenario": {"mission": "easy", "random_start": True}},
    {"reward": "v9"},
    {"seeds": [1, 1]},
    {"seeds": []},
    {"controllers": []},
    {"controllers": ["random", "random"]},
    {"controllers": [{"spec": "llm", "params": {"api_key": "x"}}]},
    {"controllers": [{"spec": "random", "id": "../x"}]},
    {"metrics": ["vibes"]},
    {"reference": "ppo"},
    {"contract": "obs_v9/action_v1"},
])
def test_manifest_rejects(bad):
    with pytest.raises(ValidationError):
        manifest(**bad)


def test_manifest_round_trip_and_fingerprint(tmp_path):
    import yaml
    m = manifest()
    path = tmp_path / "m.yaml"
    path.write_text(yaml.safe_dump(m.model_dump(mode="json")), encoding="utf-8")
    assert Manifest.load(path) == m
    assert manifest(name="other", runtime={"workers": 4}).fingerprint == m.fingerprint
    assert manifest(engine={"max_steps": 61}).fingerprint != m.fingerprint


# --- scenario ---------------------------------------------------------------

def test_controllers_meet_the_same_faults():
    m = manifest(engine={"max_steps": 200})
    _, a = episode(m, Scripted())
    _, b = episode(m, Scripted([5, 3, 5, 3]))
    pd.testing.assert_series_equal(a["faults"]["event_id"], b["faults"]["event_id"])
    assert len(a["faults"]) > 0


def test_injection_and_initial_state():
    m = manifest(scenario={"radiation": "none", "initial": {"battery": 0.5},
                           "injections": [{"step": 7, "fault": "LATCH_UP", "severity": 3}]})
    _, logs = episode(m, Scripted())
    assert logs["faults"][["fault", "step", "severity"]].values.tolist() == [["LATCH_UP", 7, 3]]
    assert logs["audit"]["battery_level"][0] == 0.5
    assert logs["audit"]["latchup_flag"][7] == 1


def test_concurrent_faults_are_distinct_and_close():
    m = manifest(engine={"max_steps": 200},
                 scenario={"radiation": [0.1, 0.5], "concurrent": [2, 4], "random_start": True})
    batteries = set()
    for seed in range(20):
        env = build_env(m, seed)
        env.reset(seed=seed)
        events = env.core.injector.schedule.events
        assert 2 <= len(events) <= 4
        assert len({e.fault_type for e in events}) == len(events)
        assert max(e.step for e in events) - min(e.step for e in events) < 10
        assert 0.1 <= env.radiation_intensity <= 0.5
        batteries.add(env.core.state.battery_level)
    assert len(batteries) == 20


def test_fault_types_limit_the_schedule():
    m = manifest(engine={"max_steps": 500}, scenario={"radiation": "storm", "fault_types": ["LATCH_UP"]})
    _, logs = episode(m, Scripted())
    assert set(logs["faults"]["fault"]) == {"LATCH_UP"}


# --- what controllers see ---------------------------------------------------

def test_telemetry_controller_gets_no_hidden_state():
    c = Scripted([7])
    episode(manifest(), c)
    obs, info = c.seen[1]
    assert obs.shape == (len(OBS_V1.names),)
    assert set(info) == {"step", "diagnosis"}
    assert set(info["diagnosis"]) == {"subsystem", "temperature", "trend", "confidence",
                                      "fault_probabilities", "top_fault"}


def test_public_log_has_no_hidden_columns():
    _, logs = episode(manifest(), Scripted([7]))
    hidden = [c for c in logs["steps"] if any(
        w in c for w in ("flag", "true", "corrupt", "battery_level", "cpu_health", "communication"))]
    assert hidden == []


def test_privileged_decision_stays_in_the_audit_log():
    class Peek(Scripted):
        decision = {"flags": [1, 0]}
    _, logs = episode(manifest(), Peek(track="privileged"))
    assert logs["steps"]["decision"].isna().all()
    assert logs["audit"]["decision"].notna().any()


# --- failures ---------------------------------------------------------------

@pytest.mark.parametrize("action", [8, -1, 1.5, "warp", None])
def test_invalid_action_ends_the_episode_as_an_error(action):
    summary, logs = episode(manifest(), Scripted([0, 0, action]))
    assert summary["status"] == "error" and summary["steps"] == 2
    assert len(logs["steps"]) == 3    # two actions and the final row


def test_controller_exception_is_recorded_and_counted(tmp_path):
    @register_controller("raises_for_test")
    class Raises(Controller):
        def act(self, obs, info):
            raise RuntimeError("boom")

    r = run(manifest(controllers=["raises_for_test", "no_action"]), tmp_path)
    failed = json.loads((r.path / "results.json").read_text())["controllers"]["raises_for_test"]
    assert failed["n_failed"] == failed["episodes"] == 2
    assert failed["metrics"]["survival"]["mean"] == 0.0
    assert r.meta["status"] == "completed"


def test_slow_controller_times_out():
    import time

    class Slow(Controller):
        def act(self, obs, info):
            time.sleep(0.02)
            return 0
    summary, _ = episode(manifest(runtime={"episode_timeout_s": 0.05}), Slow())
    assert summary["status"] == "timeout"


# --- recovery ---------------------------------------------------------------

def test_recovery_needs_a_stable_return():
    values = np.array([0.4, 0.8, 0.5, 0.8, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    r = recovery_of("THERMAL_RUNAWAY", 1, {"cpu_temperature": values})
    assert (r["outcome"], r["resolved_at"], r["confirmed_at"], r["steps_to_recovery"]) == ("recovered", 4, 8, 3)
    assert r["impact"] == pytest.approx(0.4)


def test_recovery_absorbed_and_unrecovered():
    assert recovery_of("THERMAL_RUNAWAY", 1, {"cpu_temperature": np.full(9, 0.4)})["outcome"] == "absorbed"
    hot = np.array([0.4] + [0.9] * 9)
    assert recovery_of("THERMAL_RUNAWAY", 1, {"cpu_temperature": hot})["outcome"] == "unrecovered"


def test_acting_alone_earns_no_recovery():
    """An unrelated action must not change the outcome of a memory fault."""
    m = manifest(scenario={"radiation": "none",
                           "injections": [{"step": 3, "fault": "MEMORY_CORRUPTION", "severity": 3}]})
    assert episode(m, Scripted())[1]["faults"]["outcome"].tolist() == ["unrecovered"]
    assert episode(m, Scripted([0] * 5 + [3]))[1]["faults"]["outcome"].tolist() == ["unrecovered"]
    assert episode(m, Scripted([0] * 5 + [2] * 6))[1]["faults"]["outcome"].tolist() == ["recovered"]


def test_losing_the_spacecraft_does_not_avoid_later_faults():
    m = manifest(scenario={"radiation": "none", "initial": {"battery": 0.11},
                           "injections": [{"step": 50, "fault": "LATCH_UP"}]})
    summary, logs = episode(m, Scripted())
    assert summary["terminated"] and summary["steps"] < 50
    assert logs["faults"]["outcome"].tolist() == ["not_reached"]


def test_mixed_outcomes_can_be_stored(tmp_path):
    """not_reached rows have no measurements; they must merge with rows that do."""
    m = manifest(controllers=["no_action"], scenario={
        "radiation": "none", "initial": {"battery": 0.15},
        "injections": [{"step": 2, "fault": "LATCH_UP"}, {"step": 400, "fault": "LATCH_UP"}]},
        engine={"max_steps": 500})
    r = run(m, tmp_path)
    assert set(r.faults["outcome"]) >= {"not_reached"} and len(r.faults) == 4


def test_recovery_rate_counts():
    faults = [{"outcome": o} for o in ("recovered", "unrecovered", "absorbed", "not_reached")]
    e = Episode("c", 0, {}, {}, faults)
    assert METRICS["recovery_rate"](e) == pytest.approx(1 / 3)
    assert np.isnan(METRICS["recovery_rate"](Episode("c", 0, {}, {}, [{"outcome": "absorbed"}])))


# --- storage ----------------------------------------------------------------

@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    return run(manifest(), tmp_path_factory.mktemp("runs"))


def test_run_directory(stored):
    assert {p.name for p in stored.path.iterdir()} == {
        "run.json", "results.json", "steps.parquet", "audit.parquet", "faults.parquet"}
    assert stored.meta["manifest"]["engine"]["preset"] == "default_v1"
    assert verify_results(stored) == []


def test_two_runs_are_identical_except_latency(stored, tmp_path):
    again = run(manifest(), tmp_path)
    drop = ["run_id", "latency_ms"]
    pd.testing.assert_frame_equal(stored.steps.drop(columns=drop), again.steps.drop(columns=drop))
    pd.testing.assert_frame_equal(stored.audit.drop(columns="run_id"), again.audit.drop(columns="run_id"))


def test_parallel_matches_serial(stored, tmp_path):
    again = run(manifest(runtime={"workers": 2}), tmp_path)
    pd.testing.assert_series_equal(stored.steps["reward_total"], again.steps["reward_total"])


def test_tampering_is_detected(stored, tmp_path):
    import shutil
    copy = tmp_path / "copy"
    shutil.copytree(stored.path, copy)
    results = json.loads((copy / "results.json").read_text())
    results["controllers"]["random"]["metrics"]["survival"]["mean"] = 1.0
    (copy / "results.json").write_text(json.dumps(results))
    assert verify_results(Run.load(copy)) == ["random"]
    stored.steps.assign(reward_total=99.0).to_parquet(copy / "steps.parquet", index=False)
    with pytest.raises(StoreError, match="checksum"):
        Run.load(copy)


def test_replay_matches_the_log_and_hides_truth(stored):
    frames = list(stored.replay("random", 1))
    log = stored.steps.query("controller_id == 'random' and seed == 1")
    assert [f["action"] for f in frames[:-1]] == log["action"].dropna().astype(int).tolist()
    assert frames[-1]["action"] is None
    assert "truth" not in frames[0]
    assert "seu_flag" in next(stored.replay("random", 1, audit=True))["truth"]
    with pytest.raises(StoreError):
        list(stored.replay("random", 99))


def test_csv_export_keeps_truth_private(stored, tmp_path):
    assert [p.name for p in stored.export_csv(tmp_path)] == ["steps.csv"]
    assert len(pd.read_csv(tmp_path / "steps.csv")) == len(stored.steps)
    assert len(stored.export_csv(tmp_path, audit=True)) == 3


def test_cancel_keeps_finished_episodes_and_resume_completes(stored, tmp_path):
    def stop_after_first(done, total, summary):
        if done == 1:
            cancel(tmp_path / "r")
    partial = run(manifest(), tmp_path, run_id="r", progress=stop_after_first)
    assert partial.meta["status"] == "partial" and len(partial.meta["episodes"]) == 1
    with pytest.raises(StoreError, match="different settings"):
        run(manifest(reward="v1"), resume=tmp_path / "r")
    ran = []
    full = run(manifest(), resume=tmp_path / "r", progress=lambda d, t, s: ran.append(s["episode_id"]))
    assert len(ran) == 3 and full.meta["status"] == "completed"
    pd.testing.assert_series_equal(full.steps["reward_total"], stored.steps["reward_total"])


def test_provenance_names_no_person_or_machine(stored):
    import getpass
    import socket
    text = json.dumps(stored.meta).lower()
    for private in (getpass.getuser(), socket.gethostname()):
        assert len(private) < 4 or private.lower() not in text


def test_heuristics_are_deterministic():
    m = manifest(controllers=["heuristic"], reference=None)
    a, b = (episode(m, make_controller("heuristic"))[1]["steps"]["action"].dropna().tolist() for _ in range(2))
    assert a == b
