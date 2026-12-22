"""Frozen benchmark definitions, engine reference values, and leaderboard checks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stratos import bench, leaderboard
from stratos.cli import main
from stratos.runner import ControllerSpec, build_env
from stratos.runner.execute import results_of
from stratos.store import Run, sha256, write_json

GOLDEN = Path(__file__).parent / "data" / "engine_reference.json"


@pytest.mark.parametrize("suite,expected", [
    ("stratos-bench-1.0", "8d5abd4c19219b64"),
    ("radiation-grid-v1", "6f1f6bb0484f1071"),
])
def test_suite_definition_is_frozen(suite, expected):
    """A changed definition must get a new suite name, not a new fingerprint here."""
    assert bench.fingerprint(suite) == expected


def engine_trace(manifest, seed=1000, steps=60):
    """The true state after a fixed action pattern. No controller is involved."""
    env = build_env(manifest, seed)
    env.reset(seed=seed)
    total = 0.0
    for i in range(steps):
        _, reward, terminated, truncated, _ = env.step((0, 2, 7, 3, 0, 5)[i % 6])
        total += reward
        if terminated or truncated:
            break
    faults = sum(len(env.core.events_at(t)) for t in range(1, steps + 1))
    return {**env.core.true_observation(), "total_reward": total, "steps": i + 1, "faults": faults}


@pytest.mark.parametrize("cell", list(bench.definition("stratos-bench-1.0")))
def test_engine_still_gives_the_reference_values(cell):
    """
    Fails when a change to the simulator alters benchmark results. Then either
    undo it, or publish a new suite version and leave this one behind.
    """
    manifest = dict(bench.manifests("stratos-bench-1.0", []))[cell]
    reference = json.loads(GOLDEN.read_text(encoding="utf-8"))[cell]
    now = engine_trace(manifest)
    assert now.keys() == reference.keys()
    for name, value in reference.items():
        assert now[name] == pytest.approx(value, abs=1e-9), name


def test_every_track_uses_held_out_seeds():
    for m in dict(bench.manifests("stratos-bench-1.0", [])).values():
        assert min(m.seed_list) == 1000
        assert [c.id for c in m.controllers] == ["no_action", "heuristic"]


def test_holdout_track_only_has_the_held_out_faults():
    manifest = dict(bench.manifests("stratos-bench-1.0", []))["holdout"]
    kinds = {e.fault_type.value for s in manifest.seed_list[:20]
             for e in build_env(manifest, s).core.injector.schedule.events}
    assert kinds == {"LATCH_UP", "POWER_FAULT"}


def test_controllers_meet_the_same_faults_under_every_noise_level():
    cells = dict(bench.manifests("stratos-bench-1.0", []))
    schedules = {build_env(cells[c], 1003).core.injector.schedule.fingerprint
                 for c in ("hard", "noise-00", "noise-40")}
    assert len(schedules) == 1


# --- leaderboard ------------------------------------------------------------

@pytest.fixture
def small_suite(monkeypatch, tmp_path):
    """Two short tracks, run for real."""
    full = bench._bench_1_0()
    cells = {c: {**full[c], "seeds": {"start": 1000, "count": 2}} for c in ("hard", "medium")}
    cells["hard"]["engine"] = {**cells["hard"]["engine"], "max_steps": 60}
    monkeypatch.setitem(bench.SUITES, "stratos-bench-1.0", lambda: cells)
    bench.run_suite("stratos-bench-1.0", [ControllerSpec(spec="diagnose_first")], tmp_path / "logs")
    return tmp_path / "logs"


@pytest.fixture
def entry(small_suite):
    return leaderboard.make_submission(small_suite, "diagnose_first", "Diagnose first", ["A. Person"])


def test_submission_round_trip(small_suite, entry, tmp_path, capsys):
    path = tmp_path / "board" / "entry.yaml"
    path.parent.mkdir()
    assert main(["submit", str(small_suite), "diagnose_first", "--author", "A. Person",
                 "--name", "Diagnose first", "--out", str(path)]) == 0
    assert leaderboard.load_entry(path) == entry
    assert entry.status == "reported"
    assert main(["leaderboard", str(path.parent)]) == 0
    assert "Diagnose first" in capsys.readouterr().out
    assert main(["leaderboard", "--check", str(path), "--logs", str(small_suite)]) == 0
    assert "diagnosis" not in json.dumps(entry.controller)


def test_inflated_result_is_found(small_suite, entry):
    entry.results["hard"].metrics["steps_to_recovery"].mean = 0.1
    assert any("do not follow from the logs" in p for p in leaderboard.score(entry, small_suite))


def test_edited_log_is_found(small_suite, entry):
    path = small_suite / "hard" / "faults.parquet"
    frame = pd.read_parquet(path)
    frame["outcome"] = "recovered"
    frame.to_parquet(path, index=False)
    assert "checksum" in leaderboard.score(entry, small_suite)[0]


def test_consistent_forgery_is_found_by_simulating_again(small_suite):
    """The forger fixes the checksum and the results too. Only the simulator can tell."""
    folder = small_suite / "hard"
    frame = pd.read_parquet(folder / "faults.parquet")
    own = frame["controller_id"] == "diagnose_first"
    assert own.any()
    frame.loc[own, "outcome"] = "recovered"
    frame.loc[own, "steps_to_recovery"] = 1.0
    frame.to_parquet(folder / "faults.parquet", index=False)
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    meta["checksums"]["faults.parquet"] = sha256(folder / "faults.parquet")
    write_json(folder / "run.json", meta)
    write_json(folder / "results.json", results_of(Run.load(folder)))
    forged = leaderboard.make_submission(small_suite, "diagnose_first", "Forged", ["A"])
    assert forged.results["hard"].metrics["recovery_rate"].mean == 1.0
    problems = leaderboard.score(forged, small_suite)
    assert problems and all("faults differs" in p for p in problems)


@pytest.mark.parametrize("change,message", [
    ({"suite_fingerprint": "0" * 16}, "another definition"),
    ({"status": "verified"}, "names who verified"),
    ({"logs": "http://example.org/x"}, "https"),
    ({"extra": 1}, "extra"),
    ({"results": {}}, "needs results"),
])
def test_invalid_entries_are_refused(entry, change, message, tmp_path):
    import yaml
    path = tmp_path / "e.yaml"
    path.write_text(yaml.safe_dump({**entry.model_dump(mode="json"), **change}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        leaderboard.load_entry(path)


def test_trial_runs_cannot_be_submitted(small_suite, tmp_path):
    bench.run_suite("stratos-bench-1.0", [], tmp_path / "trial", episodes=1)
    with pytest.raises(ValueError, match="does not use the settings"):
        leaderboard.make_submission(tmp_path / "trial", "heuristic", "x", ["A"])


def test_privileged_entries_are_ranked_apart(entry, tmp_path):
    other = entry.model_copy(update={"name": "Oracle", "track": "privileged"})
    for i, e in enumerate((entry, other)):
        (tmp_path / f"{i}.yaml").write_text(leaderboard.dump_entry(e), encoding="utf-8")
    text = leaderboard.board(tmp_path)
    assert text.index("Diagnose first") < text.index("**Privileged entries") < text.index("Oracle")


def test_published_entries_are_valid():
    for path in (Path(__file__).parents[1] / "leaderboard").glob("*.yaml"):
        leaderboard.load_entry(path)


def test_diagnose_first_follows_the_report():
    from stratos.controllers import make_controller
    c = make_controller("diagnose_first")
    c.reset(0)
    obs = np.array([.85, .4, .9, .3, .3, 1.0, .3, 0, 0, 0, 0], dtype=np.float32)
    assert c.act(obs, {"diagnosis": None}) == 0
    worse = obs.copy()
    worse[5] = 0.9
    assert c.act(worse, {"diagnosis": None}) == 7
    assert c.act(worse, {"diagnosis": {"top_fault": "memory"}}) == 2
    assert c.act(obs, {"diagnosis": None}) == 0
