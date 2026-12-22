"""
Fills {{ name }} markers in the pages with tables made from the code, so the
reference pages cannot drift from it. mkdocs runs on_page_markdown for each page.
"""

import argparse
import inspect
import re
import tempfile

from pydantic import BaseModel

from stratos import bench, cli
from stratos.contracts import ACTION_NAMES, OBS_V1, PRIVILEGED_V1
from stratos.controllers.base import _REGISTRY
from stratos.environment import fault_injection as faults
from stratos.environment.actions import ACTION_COSTS, _Coefficients
from stratos.environment.custom_faults import RECOVERY_RULES
from stratos.environment.diagnosis import SUBSYSTEMS
from stratos.environment.state_model import PHYSICS_PRESETS, StateBounds, StateTransition
from stratos.metrics import METRICS
from stratos.runner import Manifest, run
from stratos.runner import manifest as sections

PHYSICS = {
    "alpha_heat_gen": "computer heating per unit of load",
    "beta_cooling": "computer cooling per unit of headroom, 1 - temperature",
    "cooling_headroom": "smallest headroom, so cooling never stops",
    "gamma_latchup": "relative rise of the current while the latch-up flag is up",
    "delta_recovery": "relative fall of the current otherwise",
    "eta_memory_damage": "memory lost in the step after an upset",
    "mu_memory_repair": "memory repaired by one scrub",
    "solar_charge": "constant charge added to battery_soc",
    "workload_noise_std": "standard deviation of the computer load",
}
MISSION_PHYSICS = {
    "POWER_DRAW_RATE": "battery_level lost every step; nothing recharges it",
    "HEAT_GAIN": "heating of temperature per unit of missing battery_level",
    "COOLING_RATE": "constant cooling of temperature",
    "SAFE_TEMP_THRESHOLD": "temperature above which the computer is damaged",
    "THERMAL_STRESS_COEFFICIENT": "cpu_health lost per unit above that threshold",
    "CPU_CRITICAL_THRESHOLD": "cpu_health below which the link degrades",
    "COMM_DEGRADATION_COEFFICIENT": "link quality lost per unit below that threshold",
    "VOLTAGE_NOMINAL": "bus voltage at full charge",
    "VOLTAGE_LAG": "share of the distance to the target voltage covered per step",
    "PWR_TEMP_CURRENT_GAIN": "regulator heating per unit of current",
    "PWR_TEMP_AMBIENT_GAIN": "regulator heating per unit of temperature",
    "PWR_TEMP_COOLING": "constant regulator cooling",
}
LIMITS = {
    "battery_critical": "mission lost when battery_level is below",
    "temperature_max": "mission lost when temperature is above",
    "cpu_min": "mission lost when cpu_health is below",
    "comms_min": "mission lost when communication_health is below",
    "memory_fault_thresh": "memory fault flag stays up while memory_integrity is below",
}
FAULTS = {
    "SEU": ("rate x intensity", "cpu_health falls; the flag then removes some memory_integrity",
            "reset for the computer and memory_scrub for the memory"),
    "LATCH_UP": ("rate x intensity x (1 + power_temperature)",
                 "battery_level falls, temperature jumps, current_draw surges",
                 "load_shedding or thermal_throttle; isolate damps the surge"),
    "THERMAL_RUNAWAY": ("rate x max(0, cpu_temperature - 0.70)", "cpu_temperature jumps",
                        "thermal_throttle or load_shedding"),
    "MEMORY_CORRUPTION": ("rate x intensity x (1 + seu_flag)", "memory_integrity falls", "memory_scrub"),
    "POWER_FAULT": ("rate x (1 + power_temperature)", "voltage swings and battery_soc falls",
                    "usually fades; no action was faster than waiting"),
}
ACTIONS = {
    "no_action": ("nothing", ""), "reset": ("restores cpu_health", "SR"),
    "memory_scrub": ("repairs memory_integrity, raises load a little", "MS"),
    "load_shedding": ("lowers load, current and temperature", "LS"),
    "power_cycle": ("sets voltage to nominal; current rises by 0.20", "PC"),
    "thermal_throttle": ("lowers load and temperature", "TT"),
    "isolate": ("lowers load, damps a latch-up surge", "IS"),
    "diagnose": ("returns a report, changes nothing", ""),
}


def table(head, rows):
    cell = lambda v: str(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    return "\n".join("| " + " | ".join(map(cell, r)) + " |" for r in (head, ["---"] * len(head), *rows))


def first_line(f):
    return " ".join((inspect.getdoc(f) or "").split("\n\n")[0].split())


def physics():
    names = list(PHYSICS_PRESETS)
    return table(["Coefficient", "Meaning", *names], [
        (f"`{k}`", text, *(getattr(PHYSICS_PRESETS[n], k) for n in names)) for k, text in PHYSICS.items()])


def mission_physics():
    return table(["Coefficient", "Meaning", "Value"],
                 [(f"`{k}`", text, getattr(StateTransition, k)) for k, text in MISSION_PHYSICS.items()])


def limits():
    bounds = StateBounds()
    return table(["Limit", "Meaning", "Value"], [(f"`{k}`", v, getattr(bounds, k)) for k, v in LIMITS.items()])


def fault_types():
    rules = {n: "; ".join(f"`{v}` {'>=' if d > 0 else '<='} {'min' if d > 0 else 'max'}(before, {limit}) "
                          f"{'-' if d > 0 else '+'} {tolerance}" for v, d, limit, tolerance in r)
             for n, r in RECOVERY_RULES.items()}
    return table(["Fault", "Chance per step", "Damage", "What helps", "Counts as recovered when"],
                 [(f"`{n}`", *FAULTS[n], rules[n]) for n in RECOVERY_RULES])


def profiles():
    names = ("radiation_intensity", "base_seu_rate", "base_latchup_rate", "base_thermal_rate", "base_memory_rate",
             "base_power_rate", "seu_mag_range", "latchup_drain_range", "latchup_heat_range",
             "thermal_runaway_rate", "memory_corruption_rate", "power_fault_voltage_noise",
             "power_fault_battery_drain", "telemetry_noise_max")
    chosen = faults.PROFILE_SETS[faults.DEFAULT_PROFILE_SET]
    return table(["Setting", *chosen], [(f"`{n}`", *(getattr(p, n) for p in chosen.values())) for n in names])


def observations():
    return "\n\n".join(
        f"**`{c.name}`**, {c.track} track, {c.dim} values\n\n" + table(
            ["Index", "Field", "Range", "Meaning"],
            [(i, f"`{f.name}`", f"{f.low:g} to {f.high:g}", f.description) for i, f in enumerate(c.fields)])
        for c in (OBS_V1, PRIVILEGED_V1))


def actions():
    def cost(prefix, *names):
        return next((getattr(_Coefficients, f"{prefix}_{n}") for n in names if hasattr(_Coefficients, f"{prefix}_{n}")), 0)
    return table(["ID", "Command", "Effect", "battery_level", "Link quality", "Reward cost"], [
        (i, f"`{n}`", ACTIONS[n][0], cost(ACTIONS[n][1], "BATTERY_COST"),
         cost(ACTIONS[n][1], "COMMS_PENALTY", "COMMS_DELTA"), ACTION_COSTS[i]) for i, n in enumerate(ACTION_NAMES)])


def diagnosis_classes():
    return table(["Class", "Subsystem"], [(f"`{k}`", v) for k, v in SUBSYSTEMS.items()])


def metrics():
    return table(["Metric", "Meaning"], [(f"`{n}`", first_line(f)) for n, f in METRICS.items()])


def controllers():
    return table(["Name", "Track", "Description"], [
        (f"`{n}`", getattr(f, "track", "from the checkpoint"), first_line(f)) for n, f in sorted(_REGISTRY.items())])


def manifest():
    out = []
    for name, model in (("Top level", Manifest), ("engine", sections.Engine), ("scenario", sections.Scenario),
                        ("scenario.injections[]", sections.Injection), ("scenario.initial", sections.Initial),
                        ("seeds", sections.Seeds), ("controllers[]", sections.ControllerSpec),
                        ("runtime", sections.Runtime)):
        rows = []
        for key, info in model.model_fields.items():
            default = "required" if info.is_required() else info.get_default(call_default_factory=True)
            if isinstance(default, BaseModel) or key in ("metrics", "stratos"):
                default = "see below" if key != "stratos" else "this version"
            kind = re.sub(r"typing\.|stratos\.[a-z_.]+\.|<class '|'>", "", str(info.annotation))
            rows.append((f"`{key}`", f"`{kind}`", default if default in ("required", "see below") else f"`{default}`"))
        out.append(f"### {name}\n\n" + table(["Key", "Type", "Default"], rows))
    return "\n\n".join(out)


def tracks():
    cells = bench.definition(bench.DEFAULT_SUITE)
    rows = []
    for name, c in cells.items():
        s = c["scenario"]
        what = f"mission `{s['mission']}`" if s.get("mission") else (
            f"radiation {s['radiation']}" + (f", {s['concurrent'][0]} to {s['concurrent'][1]} faults" if s.get("concurrent") else ""))
        if s.get("fault_types"):
            what += ", only " + " and ".join(s["fault_types"])
        rows.append((f"`{name}`", what, c["engine"]["max_steps"], c["seeds"]["count"], f"{s['diagnosis_noise']:.0%}"))
    return table(["Track", "Scenario", "Steps", "Seeds", "Diagnosis noise"], rows)


def suite_fingerprint():
    return f"`{bench.fingerprint(bench.DEFAULT_SUITE)}`"


def log_columns():
    with tempfile.TemporaryDirectory() as folder:
        stored = run(Manifest(engine={"max_steps": 2}, controllers=["no_action"], seeds=[0]), folder)
        return "\n\n".join(f"**`{n}.parquet`**: " + ", ".join(f"`{c}`" for c in getattr(stored, n).columns)
                           for n in ("steps", "audit", "faults"))


def commands():
    parser = cli.build_parser()
    parser.formatter_class = lambda prog: argparse.HelpFormatter(prog, width=100)
    subs = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    out = []
    for name, p in subs.choices.items():
        p.formatter_class = parser.formatter_class
        out.append(f"### stratos {name}\n\n```text\n{p.format_help().strip()}\n```")
    return "\n\n".join(out)


TABLES = {f.__name__: f for f in (
    physics, mission_physics, limits, fault_types, profiles, observations, actions, diagnosis_classes, metrics,
    controllers, manifest, tracks, suite_fingerprint, log_columns, commands)}


def on_page_markdown(markdown, **_):
    return re.sub(r"\{\{ (\w+) \}\}", lambda m: TABLES[m[1]](), markdown)
