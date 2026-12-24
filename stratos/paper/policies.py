"""Public observation policies. No simulator object or reward is supplied."""

from __future__ import annotations

import json

import numpy as np

from stratos.contracts import ACTION_NAMES, OBS_V1
from stratos.environment.diagnosis import FAULT_CLASSES

from .environment import REPAIR, View

METHODS = ("noop", "random", "heuristic", "mlp-ppo", "lstm-ppo", "qwen-ppo", "qwen-grpo")


def parse(text: str) -> int:
    command = text.strip().lower().removeprefix("action:").strip()
    return ACTION_NAMES.index(command) if command in ACTION_NAMES else 0


def baseline(method: str, view: View, rng: np.random.Generator, diagnosis: bool = True) -> int:
    if method == "noop":
        return 0
    if method == "random":
        return int(rng.integers(8 if diagnosis else 7))
    if method == "heuristic":
        if view.report:
            return REPAIR.get(view.report["top_fault"], 0)
        return 7 if diagnosis else 0
    raise ValueError(method)


def risk(obs: tuple[float, ...]) -> str:
    stress = max(1 - obs[2], obs[3], obs[4], 1 - obs[5], obs[6])
    return ("LOW", "MODERATE", "HIGH", "CRITICAL")[sum(stress >= x for x in (0.45, 0.65, 0.85))]


def prompt(view: View, role: str, diagnosis: bool = True) -> str:
    """One constrained next token per role, with the same ordering throughout training."""

    def values(x):
        return ",".join(str(round(100 * v)) for v in x)

    history = "\n".join(values(x) + " " + ACTION_NAMES[a] for x, a in view.history)
    telemetry = (
        f"Percent units. {','.join(OBS_V1.names)}\nPrevious:\n{history}\nNow:{values(view.obs)} {risk(view.obs)}"
    )
    choices: tuple[str, ...]
    if role == "diagnostic":
        report = None
        if view.report:
            report = {k: round(v, 4) if isinstance(v, float) else v for k, v in view.report.items()}
            report["fault_probabilities"] = {k: round(v, 4) for k, v in view.report["fault_probabilities"].items()}
        task = "Estimate the active fault. Probe: " + json.dumps(report, separators=(",", ":"))
        choices = FAULT_CLASSES
    else:
        task = "Recover the spacecraft. The final six soft inputs encode probabilities in order " + ",".join(
            FAULT_CLASSES
        )
        choices = ACTION_NAMES if diagnosis else ACTION_NAMES[:7]
    return f"{task}\n{telemetry}\n" + ", ".join(f"{i}={x}" for i, x in enumerate(choices)) + "\nAnswer:"
