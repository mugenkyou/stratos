from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from stratos.contracts import ACTION_NAMES, COMMAND_TO_ACTION
from stratos.interface.llm_interface import parse_action, render_observation
from stratos.evaluation.scoring import score_trajectory
from stratos.evaluation.trajectory import EvaluationTrajectory
from stratos.tasks.registry import resolve_task_bundle, list_registered_tasks


def safe_score(score: float) -> float:
    return min(max(round(float(score), 4), 0.01), 0.99)


TASK_DESCRIPTIONS: Dict[str, str] = {
    "easy_single_fault_recovery": "Recover from a single SEU fault efficiently.",
    "medium_thermal_stabilization": "Reduce thermal stress under high load conditions.",
    "hard_multi_fault_survival": "Survive a high-radiation multi-fault scenario.",
}


def _build_prompt(task_name: str, observation_text: str, step: int, max_steps: int) -> str:
    description = TASK_DESCRIPTIONS.get(task_name, task_name)
    commands = ", ".join(ACTION_NAMES)
    return (
        f"Task: {task_name}\n"
        f"Goal: {description}\n"
        f"Step: {step}/{max_steps}\n"
        f"Valid commands: {commands}\n\n"
        f"Observation:\n{observation_text}\n\n"
        "Return exactly one command name."
    )


def run_task_with_trajectory(
    task_name: str,
    model: Callable[[str], str],
    seed: int,
    max_steps: Optional[int] = None,
) -> tuple[float, EvaluationTrajectory]:
    """
    Run a mission with ``model(prompt) -> text``; returns (score, trajectory).

    The model sees telemetry only. The trajectory holds the true state, which
    the graders need. An exception raised by the model ends the run.
    """
    task = resolve_task_bundle(task_name).task
    limit = task.max_steps if max_steps is None else min(task.max_steps, int(max_steps))

    env = task.build_gym_env(seed)
    obs, _ = env.reset(seed=seed)
    trajectory = EvaluationTrajectory()
    trajectory.start(env.core.true_observation())

    diagnosis = None
    for step in range(1, limit + 1):
        prompt = _build_prompt(task.name, render_observation(obs, diagnosis), step, limit)
        command = parse_action(model(prompt)).command
        obs, reward, terminated, truncated, info = env.step(COMMAND_TO_ACTION[command])
        diagnosis = info["diagnosis"]
        trajectory.append_step(
            action=command, reward=reward, done=terminated or truncated,
            next_observation=env.core.true_observation(), info=info,
        )
        if terminated or truncated:
            break
    return score_trajectory(task.name, trajectory), trajectory


def run_task(task_name: str, model: Callable[[str], str], seed: int) -> float:
    """Run a task and return only the final score."""
    score, _ = run_task_with_trajectory(task_name, model, seed)
    return safe_score(score)


def run_all_tasks(model: Callable[[str], str], seed: int) -> Dict[str, float]:
    """Run all registered tasks with a shared model and return per-task scores."""
    results: Dict[str, float] = {}
    for task_name in list_registered_tasks():
        results[task_name] = run_task(task_name, model, seed)
    return results


__all__ = ["run_task", "run_task_with_trajectory", "run_all_tasks"]


