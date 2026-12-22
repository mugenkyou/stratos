"""Every example in the documentation works against the real package."""

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import stratos as st
from stratos.cli import build_parser

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
NOTEBOOK = ROOT / "notebooks" / "tutorial.ipynb"


def blocks(path, language):
    return re.findall(rf"^```{language}\n(.*?)^```", path.read_text(encoding="utf-8"), re.S | re.M)


def commands(path):
    lines = "\n".join(blocks(path, "bash")).replace("\\\n", " ").splitlines()
    return [shlex.split(line, comments=True) for line in lines if line.startswith(("stratos ", "python training/"))]


@pytest.fixture
def registry():
    """Examples register controllers and faults; remove them afterwards."""
    from stratos.controllers.base import _REGISTRY
    from stratos.environment.custom_faults import CUSTOM_FAULTS
    saved = dict(_REGISTRY), dict(CUSTOM_FAULTS)
    yield
    for current, before in zip((_REGISTRY, CUSTOM_FAULTS), saved):
        current.clear()
        current.update(before)


@pytest.mark.parametrize("path", [p for p in PAGES if blocks(p, "python")], ids=lambda p: p.stem)
def test_python_examples_run(path, registry, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    exec(compile("\n".join(blocks(path, "python")), str(path), "exec"), {"__name__": "example"})


@pytest.mark.parametrize("path", [p for p in PAGES if blocks(p, "yaml")], ids=lambda p: p.stem)
def test_manifest_examples_are_valid(path):
    for text in blocks(path, "yaml"):
        st.Manifest(**yaml.safe_load(text))


@pytest.mark.parametrize("path", [p for p in PAGES if commands(p)], ids=lambda p: p.stem)
def test_commands_exist(path):
    for command in commands(path):
        if command[0] == "stratos" and command[1] != "serve":
            build_parser().parse_args(command[1:])
        elif command[0] == "python":
            assert (ROOT / command[1]).exists()


def test_tutorial_commands_run(tmp_path):
    pytest.importorskip("stable_baselines3")
    for command in commands(ROOT / "docs" / "getting-started.md"):
        if command[1] == "serve":    # never ends
            continue
        command = [str(ROOT / c) if c.startswith(("examples/", "training/")) else c for c in command]
        start = [sys.executable, "-m", "stratos"] if command[0] == "stratos" else [sys.executable]
        result = subprocess.run(start + command[1:], cwd=tmp_path, capture_output=True, text=True, encoding="utf-8")
        assert result.returncode == 0, result.stderr[-2000:]


def test_notebook_matches_the_tutorials():
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) + "\n" for c in cells if c["cell_type"] == "code"]
    assert "pip install" in code[0]
    assert code[1:] == blocks(ROOT / "docs" / "getting-started.md", "python")


def test_generated_tables_cover_the_code():
    sys.path.insert(0, str(ROOT / "docs"))
    try:
        import hooks
    finally:
        sys.path.pop(0)
    from dataclasses import fields

    from stratos.contracts import ACTION_NAMES
    from stratos.environment.custom_faults import RECOVERY_RULES
    from stratos.environment.state_model import PhysicsConfig, StateBounds
    assert set(hooks.PHYSICS) == {f.name for f in fields(PhysicsConfig)} - {"name"}
    assert set(hooks.LIMITS) == {f.name for f in fields(StateBounds)}
    assert set(hooks.FAULTS) == set(RECOVERY_RULES) and tuple(hooks.ACTIONS) == ACTION_NAMES
    used = {m for p in PAGES for m in re.findall(r"\{\{ (\w+) \}\}", p.read_text(encoding="utf-8"))}
    assert used == set(hooks.TABLES)
    assert all(hooks.TABLES[name]() for name in used)
