"""Public API, Gymnasium IDs, extension points and plugin loading."""

import json
import os
import subprocess
import sys
from pathlib import Path

import gymnasium
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import stratos as st
from stratos import plugins
from stratos.cli import main
from stratos.environment.custom_faults import CUSTOM_FAULTS
from stratos.environment.fault_injection import STATE_FAULTS, FaultSchedule, get_profile
from stratos.runner import Manifest, build_env

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples/stratos-example-plugin/stratos_example_plugin/__init__.py"
SCRIPT = ROOT / "examples/my_controller.py"


@pytest.fixture(autouse=True)
def clean_registries(monkeypatch):
    """Every test starts without plugins and leaves none behind."""
    monkeypatch.setenv(plugins.VARIABLE, "")
    saved = [dict(r) for r in plugins._registries()]
    loaded = dict(plugins._loaded)
    yield
    for registry, before in zip(plugins._registries(), saved):
        registry.clear()
        registry.update(before)
    plugins._loaded.clear()
    plugins._loaded.update(loaded)


@pytest.fixture
def example(tmp_path):
    """The example plugin, loaded from its file."""
    copy = tmp_path / "example_plugin.py"
    copy.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    plugins.add_plugin_file(copy)
    return copy


# --- public API -------------------------------------------------------------

def test_every_public_name_resolves():
    for name in st.__all__:
        assert getattr(st, name) is not None
    with pytest.raises(AttributeError):
        st.nonsense


def test_import_loads_no_optional_package():
    code = ("import sys, stratos.runner; "
            "print([m for m in ('torch','causallearn','fastapi','openenv','transformers') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, check=True)
    assert out.stdout.strip() == "[]"


def test_compare_from_python(tmp_path):
    run = st.compare(["heuristic", "b=random"], episodes=2, max_steps=20, out=tmp_path)
    assert set(st.results(run)) == {"no_action", "heuristic", "b"}
    assert "| heuristic |" in st.table(st.load_run(run.path))


# --- Gymnasium IDs ----------------------------------------------------------

@pytest.mark.parametrize("name", ["Stratos/FaultRecovery-v1", "Stratos/FaultRecovery-Hard-v1"])
def test_registered_environments_pass_the_gymnasium_checker(name):
    env = gymnasium.make(name, max_steps=50)
    check_env(env.unwrapped, skip_render_check=True)


def test_gym_episode_equals_the_runner_episode():
    env = gymnasium.make("Stratos/FaultRecovery-v1", radiation="storm", max_steps=100).unwrapped
    manifest = Manifest(engine={"max_steps": 100}, scenario={"radiation": "storm"}, controllers=["random"])
    other = build_env(manifest, 17)
    a, _ = env.reset(seed=17)
    b, _ = other.reset(seed=17)
    for step in range(100):
        action = (0, 2, 3, 5, 7)[step % 5]    # reset and isolate would end the mission early
        np.testing.assert_array_equal(a, b)
        a, ra, *_ = env.step(action)
        b, rb, *_ = other.step(action)
        assert ra == rb


def test_gym_resets_without_a_seed_differ_but_follow_the_first_seed():
    def seeds():
        env = gymnasium.make("Stratos/FaultRecovery-Hard-v1", max_steps=20).unwrapped
        env.reset(seed=3)
        return [env.reset()[0].tolist() and env.episode_seed for _ in range(3)]
    first = seeds()
    assert len(set(first)) == 3 and first == seeds()


# --- extension points -------------------------------------------------------

def test_plugin_runs_end_to_end_in_worker_processes(example, tmp_path):
    run = st.run({
        "controllers": ["no_action", "battery_first"], "reference": "no_action",
        "engine": {"preset": "cubesat_example", "max_steps": 60}, "reward": "sparse_example",
        "scenario": {"fault_types": ["SEU", "SOLAR_ARRAY_DROPOUT"],
                     "injections": [{"step": 5, "fault": "SOLAR_ARRAY_DROPOUT", "severity": 2}]},
        "metrics": ["recovery_rate", "time_below_half_memory"],
        "seeds": [1, 2], "runtime": {"workers": 2},
    }, tmp_path)
    assert {e["status"] for e in run.meta["episodes"]} == {"completed"}
    placed = run.faults[(run.faults["fault"] == "SOLAR_ARRAY_DROPOUT") & (run.faults["step"] == 5)]
    assert len(placed) == 4 and (placed["severity"] == 2).all()
    assert run.meta["physics"]["beta_cooling"] == 0.02
    assert run.meta["provenance"]["plugins"][example.name]["status"] == "loaded"
    assert "reward_survival" in run.steps


def test_registered_mission_runs(example, tmp_path):
    run = st.run({"controllers": ["battery_first"], "scenario": {"mission": "hot_start"},
                  "metrics": ["mission_grade"], "seeds": [0]}, tmp_path)
    assert st.results(run)["battery_first"]["metrics"]["mission_grade"]["mean"] in (0.0, 1.0)
    assert run.audit["cpu_temperature"].iloc[0] >= 0.75


def test_custom_fault_leaves_the_builtin_faults_unchanged(example):
    profile, custom = get_profile("storm"), CUSTOM_FAULTS["SOLAR_ARRAY_DROPOUT"]
    plain = FaultSchedule.generate(profile, 5, 1000)
    extended = FaultSchedule.generate(profile, 5, 1000, [*STATE_FAULTS, custom])
    assert tuple(e for e in extended.events if e.fault_type is not custom) == plain.events
    assert len(extended.events) > len(plain.events)
    assert FaultSchedule.from_records(extended.as_records()) == extended


def test_custom_fault_is_deterministic_and_diagnosable(example):
    manifest = Manifest(controllers=["random"], engine={"max_steps": 30}, scenario={
        "radiation": "none", "diagnosis_noise": 0.0, "fault_types": ["SOLAR_ARRAY_DROPOUT"],
        "injections": [{"step": 3, "fault": "SOLAR_ARRAY_DROPOUT", "severity": 3}]})
    trace = []
    for _ in range(2):
        env = build_env(manifest, 0)
        env.reset(seed=0)
        env.step(0), env.step(0)
        *_, info = env.step(7)
        assert info["diagnosis"]["top_fault"] == "power"
        assert env.core.last_diagnosis["truth"]["severity"] == 3
        trace.append(env.core.true_observation())
    assert trace[0] == trace[1]


def test_state_dependent_custom_fault_fires(example):
    manifest = Manifest(controllers=["random"], engine={"max_steps": 500}, scenario={
        "radiation": "storm", "schedule": "state_dependent", "fault_types": ["SOLAR_ARRAY_DROPOUT"]})
    env = build_env(manifest, 0)
    env.reset(seed=0)
    for _ in range(300):
        env.step(0)
    assert {e.fault_type.value for s in range(1, 301) for e in env.core.events_at(s)} == {"SOLAR_ARRAY_DROPOUT"}


def test_physics_can_be_changed_in_the_manifest():
    m = Manifest(controllers=["random"], engine={"physics": {"beta_cooling": 0.5}})
    assert m.engine.resolved().beta_cooling == 0.5 and m.engine.resolved().name == "default_v1+custom"
    assert m.fingerprint != Manifest(controllers=["random"]).fingerprint
    for bad in ({"warp": 1.0}, {"beta_cooling": -1.0}):
        with pytest.raises(ValueError):
            Manifest(controllers=["random"], engine={"physics": bad})


@pytest.mark.parametrize("attributes,message", [
    ({}, "recovery rules"),
    ({"recovery": (("warp", 1, 1.0, 0.1),)}, "invalid recovery rule"),
    ({"recovery": (("voltage", 1, 1.0, 0.1),), "looks_like": "WARP"}, "looks_like"),
])
def test_incomplete_faults_are_refused(attributes, message):
    with pytest.raises(ValueError, match=message):
        st.register_fault("X")(type("X", (st.Fault,), attributes))


def test_builtin_names_are_protected():
    with pytest.raises(ValueError):
        st.register_fault("SEU")(type("X", (st.Fault,), {"recovery": (("voltage", 1, 1.0, 0.1),)}))
    with pytest.raises(ValueError):
        st.register_preset("classic_v1", beta_cooling=0.9)
    with pytest.raises(ValueError):
        st.register_reward("v2")(lambda *a: (0.0, {}))
    with pytest.raises(ValueError):
        st.register_controller("heuristic")(type("X", (st.Controller,), {"act": lambda *a: 0}))


# --- loading ----------------------------------------------------------------

@pytest.mark.parametrize("body,message", [
    ("", "STRATOS_CONTRACT"),
    ("STRATOS_CONTRACT = 'obs_v9/action_v1'", "obs_v9"),
    ("raise RuntimeError('boom')", "boom"),
])
def test_a_bad_plugin_leaves_nothing_registered(body, message, tmp_path):
    path = tmp_path / "bad_plugin.py"
    path.write_text("import stratos as st\n"
                    "st.register_preset('left_behind', beta_cooling=0.1)\n" + body, encoding="utf-8")
    with pytest.warns(UserWarning, match="was not loaded"), pytest.raises(ValueError, match=message):
        plugins.add_plugin_file(path)
    with pytest.raises(ValueError):
        Manifest(controllers=["random"], engine={"preset": "left_behind"})


def test_cli_plugin_file(tmp_path, capsys):
    assert main(["compare", "threshold_scrub", "--plugin", str(SCRIPT), "--episodes", "1",
                 "--max-steps", "20", "--out", str(tmp_path)]) == 0
    assert "| threshold_scrub |" in capsys.readouterr().out
    assert main(["plugins"]) == 0
    assert "my_controller.py" in capsys.readouterr().out


def test_installed_plugin_is_discovered(tmp_path):
    """Install the example as a package and use it from another process."""
    site = tmp_path / "site"
    package = site / "stratos_example_plugin"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    info = site / "stratos_example_plugin-0.1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: stratos-example-plugin\nVersion: 0.1.0\n")
    (info / "entry_points.txt").write_text("[stratos.plugins]\nexample = stratos_example_plugin\n")
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join([str(site), str(ROOT)])}
    out = subprocess.run(
        [sys.executable, "-c", "import json, stratos as st; r = st.compare(['battery_first'], episodes=1, "
         f"max_steps=20, out=r'{tmp_path / 'runs'}'); print(json.dumps(r.meta['provenance']['plugins']))"],
        capture_output=True, text=True, env=environment, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["example"] == {"version": "0.1.0", "status": "loaded", "error": None}
