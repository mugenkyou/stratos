"""The functions behind ``import stratos as st``. The CLI uses the same ones."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

from stratos.runner import ControllerSpec, Manifest
from stratos.runner import run as _run
from stratos.runner.execute import Progress
from stratos.store import Run

REFERENCE = "no_action"


def run(manifest: Union[Manifest, Mapping[str, Any], str, Path], out: "str | Path" = "runs",
        **options: Any) -> Run:
    """Run a manifest given as an object, a mapping or a YAML/JSON file."""
    if isinstance(manifest, (str, Path)):
        manifest = Manifest.load(manifest)
    elif not isinstance(manifest, Manifest):
        manifest = Manifest(**manifest)
    return _run(manifest, out, **options)


def parse_controller(text: str) -> ControllerSpec:
    """[ID=]NAME[:PATH]"""
    head, sep, rest = text.partition("=")
    return ControllerSpec(spec=rest, id=head) if sep else ControllerSpec(spec=text)


def compare(controllers: Sequence[Union[str, ControllerSpec]], radiation: str = "medium",
            episodes: int = 10, seed: int = 0, max_steps: int = 1000, preset: str = "default_v1",
            workers: int = 1, out: "str | Path" = "runs", progress: Optional[Progress] = None) -> Run:
    """
    Run controllers on the same faults. no_action is added as the reference.
    Each controller is "NAME", "NAME:PATH" or "ID=NAME:PATH".
    """
    specs = [c if isinstance(c, ControllerSpec) else parse_controller(c) for c in controllers]
    if all(s.id != REFERENCE for s in specs):
        specs.insert(0, ControllerSpec(spec=REFERENCE))
    return _run(Manifest(
        name="compare", controllers=specs, reference=REFERENCE,
        engine={"preset": preset, "max_steps": max_steps}, scenario={"radiation": radiation},
        seeds={"start": seed, "count": episodes}, runtime={"workers": workers}), out, progress=progress)


def load_run(path: "str | Path") -> Run:
    """Open a stored run and check its files against their checksums."""
    return Run.load(path)


def results(stored: Run) -> Dict[str, Any]:
    """Statistics per controller, as stored in results.json."""
    return json.loads((stored.path / "results.json").read_text(encoding="utf-8"))["controllers"]


def table(stored: Run) -> str:
    """The results as Markdown tables."""
    from stratos.bench import markdown
    return markdown(results(stored), stored.meta["controllers"])
