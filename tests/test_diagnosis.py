"""What a diagnosis can see, and how a lost spacecraft is scored."""

import pytest

from stratos.environment.custom_faults import RECOVERY_RULES
from stratos.metrics import METRICS
from stratos.runner import Manifest, build_env, run

DIAGNOSE = 7
CLASS = {"SEU": "seu", "LATCH_UP": "latchup", "THERMAL_RUNAWAY": "thermal",
         "MEMORY_CORRUPTION": "memory", "POWER_FAULT": "power"}


def env_with(fault, step=5, **scenario):
    m = Manifest(engine={"max_steps": 80}, controllers=["no_action"], seeds=[0], scenario={
        "radiation": "none", "diagnosis_noise": 0.0, "initial": {"memory": 1.0},
        "injections": [{"step": step, "fault": fault, "severity": 3}], **scenario})
    env = build_env(m, 0)
    env.reset(seed=0)
    return env


def report(env):
    return env.step(DIAGNOSE)[4]["diagnosis"]["top_fault"]


def test_lasting_damage_is_diagnosed_until_it_is_repaired():
    env = env_with("MEMORY_CORRUPTION")
    for _ in range(4):
        assert report(env) == "none"
    assert [report(env) for _ in range(10)] == ["memory"] * 10
    assert env.core.last_diagnosis["truth"]["severity"] == 3
    before = env.core.state.memory_integrity
    for _ in range(12):
        env.step(2)    # memory_scrub
    assert env.core.state.memory_integrity > before
    assert report(env) == "none"


@pytest.mark.parametrize("fault", list(RECOVERY_RULES))
def test_a_report_agrees_with_the_recovery_rules(fault):
    """Diagnosable after the fault exactly while the damage is out of range."""
    env = env_with(fault, initial={})
    truth = [env.core.true_observation()]
    named = {}
    for t in range(1, 40):
        named[t] = report(env) == CLASS[fault]
        truth.append(env.core.true_observation())
    from stratos.metrics import recovery_of
    outcome = recovery_of(fault, 5, {k: [row[k] for row in truth] for k in truth[0]})
    assert not any(named[t] for t in range(1, 5)) and named[5]
    end = outcome["resolved_at"] or 39
    assert all(named[t] for t in range(5, end)), outcome
    if outcome["resolved_at"]:    # the report is made before the physics of its step
        assert not any(named[t] for t in range(end + 2, 40)), outcome


def test_old_model_only_sees_raised_flags():
    env = env_with("SEU", diagnosis_model="flags_v1")
    seen = [report(env) for _ in range(12)]
    assert seen[4] == "seu" and seen[6:] == ["none"] * 6


def test_runs_from_before_the_setting_are_read_as_the_old_model(tmp_path):
    stored = run(Manifest(engine={"max_steps": 5}, controllers=["no_action"], seeds=[0]), tmp_path)
    assert Manifest.of_run(stored.meta).scenario.diagnosis_model == "damage_v2"
    del stored.meta["manifest"]["scenario"]["diagnosis_model"]
    assert Manifest.of_run(stored.meta).scenario.diagnosis_model == "flags_v1"


def test_a_lost_spacecraft_scores_zero_on_a_mission(tmp_path):
    stored = run(Manifest(engine={"max_steps": 30}, controllers=["random"], seeds={"start": 0, "count": 10},
                          scenario={"mission": "easy"}), tmp_path)
    episodes = stored.episodes()
    assert {bool(e.terminated) for e in episodes} == {True, False}
    for e in episodes:
        grade = METRICS["mission_grade"](e)
        assert grade > 0 and METRICS["mission_score"](e) == (0.0 if e.terminated else grade)


def test_diagnose_first_repairs_both_parts_of_an_seu(tmp_path):
    stored = run(Manifest(engine={"max_steps": 120}, controllers=["no_action", "diagnose_first"],
                          seeds={"start": 0, "count": 10}, scenario={
                              "radiation": "none", "diagnosis_noise": 0.0,
                              "injections": [{"step": 20, "fault": "SEU", "severity": 2}]}), tmp_path)
    recovered = {c: sum(e.faults[0]["outcome"] == "recovered" for e in stored.episodes() if e.controller == c)
                 for c in ("no_action", "diagnose_first")}
    assert recovered["no_action"] == 0 and recovered["diagnose_first"] >= 8
    assert not any(e.terminated for e in stored.episodes())
