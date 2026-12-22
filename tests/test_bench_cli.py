"""Benchmark suites, seed-level statistics and the command line."""

import json

import numpy as np
import pytest

from stratos import bench
from stratos.cli import main
from stratos.metrics import METRICS, Episode, bootstrap_ci, summarise
from stratos.runner import ControllerSpec


def test_radiation_grid_is_240_held_out_episodes():
    cells = dict(bench.manifests("radiation-grid-v1", [ControllerSpec(spec="heuristic")]))
    assert len(cells) == 8
    assert sum(len(m.seed_list) for m in cells.values()) == 240
    assert {m.engine.preset for m in cells.values()} == {"default_v1", "classic_v1"}
    assert {m.scenario.radiation for m in cells.values()} == {"low", "medium", "high", "storm"}
    for m in cells.values():
        assert min(m.seed_list) == 1000 and m.engine.max_steps == 1000
        assert [c.id for c in m.controllers] == ["no_action", "heuristic"]


def test_suite_definition_is_frozen():
    """A changed definition must get a new suite name, not a new fingerprint here."""
    import hashlib
    text = json.dumps(bench.SUITES["radiation-grid-v1"](), sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest()[:16] == "6f1f6bb0484f1071"


@pytest.fixture
def value_metric(monkeypatch):
    monkeypatch.setitem(METRICS, "value", lambda e: e.cache["value"])


def make(controller, seed, cell, value):
    return Episode(controller, seed, {}, {}, [], cell=cell, cache={"value": value})


def test_shared_seeds_do_not_shrink_the_interval(value_metric):
    """Copying every episode into a second cell adds no information."""
    values = np.random.default_rng(0).normal(size=30)
    once = [make("a", s, "x", v) for s, v in enumerate(values)]
    twice = once + [make("a", s, "y", v) for s, v in enumerate(values)]
    a, b = (summarise(e, ["value"])["a"]["metrics"]["value"] for e in (once, twice))
    assert a["n"] == b["n"] == 30 and a["ci95"] == b["ci95"]


def test_differences_are_paired(value_metric):
    """A constant gain on very different seeds has a zero-width interval."""
    rows = []
    for seed in range(10):
        rows += [make("no_action", seed, "", 100.0 * seed), make("a", seed, "", 100.0 * seed + 1)]
    difference = summarise(rows, ["value"], "no_action")["a"]["versus"]["metrics"]["value"]
    assert difference["mean"] == pytest.approx(1.0) and difference["ci95"] == pytest.approx([1.0, 1.0])


def test_undefined_values_reduce_n(value_metric):
    rows = [make("a", 0, "", 1.0), make("a", 1, "", float("nan"))]
    assert summarise(rows, ["value"])["a"]["metrics"]["value"]["n"] == 1


def test_bootstrap_interval_covers_the_mean():
    rng = np.random.default_rng(1)
    hits = 0
    for i in range(200):
        low, high = bootstrap_ci(rng.normal(size=30), resamples=500, seed=i)
        hits += low <= 0 <= high
    assert 0.88 <= hits / 200 <= 0.99
    assert bootstrap_ci([1.0]) is None


def test_cli_run_verify_export(tmp_path, capsys):
    path = tmp_path / "m.yaml"
    path.write_text("controllers: [no_action, random]\nengine: {max_steps: 20}\nseeds: [1, 2]\n", encoding="utf-8")
    assert main(["run", str(path), "--out", str(tmp_path / "runs")]) == 0
    assert "Telemetry track" in capsys.readouterr().out
    run_dir = next((tmp_path / "runs").iterdir())
    assert main(["verify", str(run_dir)]) == 0
    assert main(["export", str(run_dir), str(tmp_path / "csv")]) == 0
    assert (tmp_path / "csv" / "steps.csv").exists()


@pytest.mark.parametrize("argv", [
    ["run", "missing.yaml"], ["compare", "nonsense"], ["compare", "ppo:missing"], ["verify", "missing"],
    ["bench", "no_action", "--suite", "none"],
])
def test_cli_errors_are_short(argv, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(argv) == 2
    assert capsys.readouterr().err.startswith("stratos: ")


def test_small_suite_is_marked_incomplete(tmp_path, monkeypatch):
    cell = {"low": {**bench._radiation_grid()["low-default_v1"], "engine": {"max_steps": 20}}}
    monkeypatch.setitem(bench.SUITES, "tiny", lambda: cell)
    trial = bench.run_suite("tiny", [ControllerSpec(spec="random")], tmp_path, episodes=2)
    assert not trial["complete"] and trial["pooled"]["random"]["episodes"] == 2
    assert "| random |" in bench.markdown(trial["pooled"], trial["controllers"])
