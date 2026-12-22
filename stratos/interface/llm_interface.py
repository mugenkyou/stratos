"""
Text interface for language-model controllers.

render_observation() turns obs_v1 telemetry into text; parse_command() finds a
command in free text. Only public telemetry is rendered: a prompt never
contains the simulator's true fault flags.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Tuple

from stratos.contracts import ACTION_NAMES, OBS_V1
if TYPE_CHECKING:
    from stratos.interface.models import StratosAction


# ============================================================================
# 1. ACTION VOCABULARY LAYER
# ============================================================================
# Canonical action commands mapped to synonyms.
# Each key is the canonical command; each value is a list of accepted aliases.

ACTION_VOCABULARY: Dict[str, List[str]] = {
    "no_action": [
        "no_action",
        "no action",
        "do nothing",
        "wait",
        "idle",
        "noop",
    ],
    "reset": [
        "reset",
        "restart",
        "reboot",
        "system reset",
        "cold start",
    ],
    "memory_scrub": [
        "memory_scrub",
        "scrub",
        "memory scrub",
        "scrub memory",
        "fix memory",
        "repair memory",
        "memory repair",
    ],
    "load_shedding": [
        "load_shedding",
        "reduce load",
        "lower cpu",
        "shed load",
        "reduce cpu",
        "lower workload",
        "reduce workload",
    ],
    "power_cycle": [
        "power_cycle",
        "power cycle",
        "cycle power",
        "toggle power",
        "off and on",
    ],
    "thermal_throttle": [
        "thermal_throttle",
        "thermal throttle",
        "throttle",
        "reduce heat",
        "cool down",
        "slow cpu",
        "cpu throttle",
    ],
    "isolate": [
        "isolate",
        "quarantine",
        "isolate subsystem",
        "fault isolation",
        "isolation",
    ],
    "diagnose": [
        "diagnose",
        "diagnosis",
        "run diagnostics",
        "investigate",
    ],
}

_ACTION_PRIORITY: Dict[str, int] = {
    "thermal_throttle": 0,
    "memory_scrub": 1,
    "power_cycle": 2,
    "load_shedding": 3,
    "reset": 4,
    "isolate": 5,
    "diagnose": 6,
    "no_action": 7,
}


# ============================================================================
# 2. OBSERVATION RENDERER
# ============================================================================


def _get_battery_interpretation(battery: float) -> str:
    """Qualitative interpretation of battery level."""
    if battery >= 0.75:
        return "HEALTHY"
    elif battery >= 0.5:
        return "NORMAL"
    elif battery >= 0.25:
        return "LOW"
    else:
        return "CRITICAL"


def _get_temperature_interpretation(cpu_temp: float, power_temp: float) -> str:
    """Qualitative interpretation of temperature readings."""
    max_temp = max(cpu_temp, power_temp)
    if max_temp >= 0.8:
        return "CRITICAL"
    elif max_temp >= 0.6:
        return "HIGH"
    elif max_temp >= 0.3:
        return "NORMAL"
    else:
        return "LOW"


def _get_memory_interpretation(memory: float) -> str:
    """Qualitative interpretation of memory integrity."""
    if memory >= 0.8:
        return "HEALTHY"
    elif memory >= 0.6:
        return "NORMAL"
    elif memory >= 0.3:
        return "DEGRADING"
    else:
        return "CRITICAL"


def _get_load_interpretation(cpu_load: float) -> str:
    """Qualitative interpretation of CPU load."""
    if cpu_load >= 0.8:
        return "CRITICAL"
    elif cpu_load >= 0.6:
        return "HIGH"
    elif cpu_load >= 0.3:
        return "NORMAL"
    else:
        return "LOW"


def _severity_label(value: float, inverse: bool = False) -> str:
    """Map normalized values to LOW/MEDIUM/HIGH/CRITICAL consistently."""
    x = max(0.0, min(1.0, float(value)))
    if inverse:
        x = 1.0 - x

    if x >= 0.8:
        return "CRITICAL"
    if x >= 0.6:
        return "HIGH"
    if x >= 0.35:
        return "MEDIUM"
    return "LOW"


def _suggest_actions(t: Mapping[str, float]) -> List[str]:
    """Up to three corrective actions, from telemetry thresholds only."""
    scores: Dict[str, int] = {}

    def add(command: str, points: int) -> None:
        scores[command] = scores.get(command, 0) + points

    if max(t["cpu_temperature"], t["power_temperature"]) >= 0.65:
        add("thermal_throttle", 3)
    if t["cpu_load"] >= 0.65:
        add("load_shedding", 2)
    if t["memory_integrity"] <= 0.55:
        add("memory_scrub", 2)
    if t["battery_soc"] <= 0.30:
        add("load_shedding", 1)
        add("power_cycle", 1)
    if not scores:
        return ["no_action"]
    ranked = sorted(scores, key=lambda c: (-scores[c], _ACTION_PRIORITY[c]))
    return ranked[:3]


def render_observation(
    obs: Any,
    diagnosis: Optional[Mapping[str, Any]] = None,
    hints: bool = True,
) -> str:
    """
    Render one obs_v1 observation as text.

    obs may be the Gymnasium array, a mapping of field names, or a
    StratosObservation. With hints=False the threshold-based risk summary and
    action suggestions are left out, so the text holds telemetry only.
    """
    if hasattr(obs, "model_dump"):
        diagnosis = diagnosis if diagnosis is not None else obs.diagnosis
        obs = obs.model_dump()
    t = {n: float(obs[n]) for n in OBS_V1.names} if isinstance(obs, Mapping) else OBS_V1.as_dict(obs)

    battery, cpu_temp, power_temp = t["battery_soc"], t["cpu_temperature"], t["power_temperature"]
    memory, load = t["memory_integrity"], t["cpu_load"]
    severity = {
        "battery": _severity_label(battery, inverse=True),
        "temperature": _severity_label(max(cpu_temp, power_temp)),
        "memory": _severity_label(memory, inverse=True),
        "load": _severity_label(load),
    }
    lines = [
        f"Battery: {battery:.1%} ({_get_battery_interpretation(battery)}, "
        f"Severity={severity['battery']}, change {t['battery_delta']:+.4f})",
        f"Temperature: CPU {cpu_temp:.1%}, Power {power_temp:.1%} of limit "
        f"({_get_temperature_interpretation(cpu_temp, power_temp)}, "
        f"Severity={severity['temperature']}, CPU minus power {t['thermal_gradient']:+.3f})",
        f"Memory Integrity: {memory:.1%} ({_get_memory_interpretation(memory)}, "
        f"Severity={severity['memory']}, drift {t['memory_drift']:.4f})",
        f"CPU Load: {load:.1%} ({_get_load_interpretation(load)}, Severity={severity['load']})",
        f"Voltage: {t['voltage']:.1%}",
        f"Current Draw: {t['current_draw']:.1%}",
        f"Episode Progress: {t['episode_progress']:.1%}",
    ]
    if diagnosis:
        probabilities = ", ".join(
            f"{k} {v:.2f}" for k, v in sorted(
                diagnosis["fault_probabilities"].items(), key=lambda kv: -kv[1])
        )
        lines.append(
            f"Diagnosis (may be wrong): {probabilities}; subsystem {diagnosis['subsystem']}, "
            f"temperature {diagnosis['temperature']:.2f} {diagnosis['trend']}, "
            f"confidence {diagnosis['confidence']:.2f}"
        )
    if hints:
        weights = {"battery": 1, "temperature": 2, "memory": 1, "load": 0}
        score = sum(w for k, w in weights.items() if severity[k] in ("HIGH", "CRITICAL"))
        risk = ("LOW", "MEDIUM", "MEDIUM", "HIGH", "CRITICAL")[score]
        lines.append(f"System Risk: {risk}")
        lines.append(f"Suggested Actions: {', '.join(_suggest_actions(t))}")
    return "\n".join(lines)


# ============================================================================
# 3. ACTION PARSER
# ============================================================================


def _normalize_text(text: str) -> str:
    """Normalize text for matching: lowercase, strip, remove punctuation."""
    # Convert to lowercase and strip whitespace
    normalized = text.strip().lower()

    # Remove common punctuation and formatting
    normalized = re.sub(r'["\']', "", normalized)  # Remove quotes
    normalized = re.sub(r"[`*_#]", "", normalized)  # Remove markdown wrappers
    normalized = re.sub(r"[^a-z0-9_\s-]", " ", normalized)  # Remove punctuation
    normalized = normalized.replace("-", " ")
    normalized = re.sub(r"\s+", " ", normalized)  # Collapse whitespace

    return normalized.strip()


def parse_command(text: str) -> Optional[str]:
    """
    Search text for any recognized action vocabulary term.

    Tries to match the text against all known action synonyms.
    Returns the canonical command if found, None otherwise.

    Uses a greedy approach: longer matches take precedence.
    Handles word-level matching to deal with intervening words.
    """
    normalized = _normalize_text(text)

    if not normalized:
        return None

    # Split into words for word-level matching
    text_words = set(normalized.split())

    # Find all matching canonical commands
    matches: List[Tuple[str, int, int]] = []  # (command, score, match_length)

    for canonical, synonyms in ACTION_VOCABULARY.items():
        for synonym in synonyms:
            normalized_synonym = _normalize_text(synonym)
            synonym_words = normalized_synonym.split()
            if not normalized_synonym:
                continue

            # Try two matching strategies:
            # 1. Exact substring match (strict)
            if normalized_synonym in normalized:
                score = 100
                matches.append((canonical, score, len(normalized_synonym)))
            # 2. Word-level match - all synonym words appear in text (lenient)
            elif len(synonym_words) > 0 and all(
                word in text_words for word in synonym_words
            ):
                score = 50
                matches.append((canonical, score, len(normalized_synonym)))

    # Return the best command by score, match specificity, then fixed priority.
    if matches:
        matches.sort(
            key=lambda x: (
                -x[1],
                -x[2],
                _ACTION_PRIORITY.get(x[0], 99),
                x[0],
            )
        )
        return matches[0][0]

    return None


def parse_action(text: Any) -> StratosAction:
    """Command found in free text, or no_action when there is none."""
    command = parse_command(text) if isinstance(text, str) else None
    from stratos.interface.models import StratosAction    # OpenEnv is optional and slow to import
    return StratosAction(command=command or "no_action")


# ============================================================================
# 4. LLM STEP ADAPTER
# ============================================================================


def llm_step(env, llm_output_text: str) -> Tuple[str, float, bool, Dict]:
    """Step a StratosOpenEnv with free text; returns (text, reward, done, metadata)."""
    obs = env.step(parse_action(llm_output_text))
    return render_observation(obs), float(obs.reward), bool(obs.done), obs.metadata


# ============================================================================
# 5. HELPER: GET AVAILABLE_COMMANDS
# ============================================================================


def get_available_commands() -> List[str]:
    """
    Return list of all canonical action commands.

    Useful for:
      - Documenting valid actions to LLMs
      - Validating action output programmatically
      - Building action prompts

    Returns:
        List of canonical command strings (e.g., ["no_action", "reset", ...])
    """
    return list(ACTION_NAMES)


def get_action_synonyms(canonical_command: str) -> Optional[List[str]]:
    """
    Get all accepted synonyms for a canonical command.

    Args:
        canonical_command: The canonical action command (e.g., "reset")

    Returns:
        List of accepted synonyms, or None if command not recognized
    """
    return ACTION_VOCABULARY.get(canonical_command)


