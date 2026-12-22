from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

from stratos.graders.grader_easy import grade_easy
from stratos.graders.grader_hard import grade_hard
from stratos.graders.grader_medium import grade_medium
from stratos.tasks.base_task import BaseTask
from stratos.tasks.task_easy import EASY_TASK
from stratos.tasks.task_hard import HARD_TASK
from stratos.tasks.task_medium import MEDIUM_TASK


@dataclass(frozen=True)
class TaskBundle:
    task: BaseTask
    grader: Callable


_TASK_BUNDLES: Dict[str, TaskBundle] = {
    "easy": TaskBundle(task=EASY_TASK, grader=grade_easy),
    "easy_single_fault_recovery": TaskBundle(task=EASY_TASK, grader=grade_easy),
    "medium": TaskBundle(task=MEDIUM_TASK, grader=grade_medium),
    "medium_thermal_stabilization": TaskBundle(task=MEDIUM_TASK, grader=grade_medium),
    "hard": TaskBundle(task=HARD_TASK, grader=grade_hard),
    "hard_multi_fault_survival": TaskBundle(task=HARD_TASK, grader=grade_hard),
}


def available_task_names() -> Tuple[str, ...]:
    """Short mission names: the three built-in ones, then registered ones."""
    aliases = {b.task.name for b in _TASK_BUNDLES.values()}
    return tuple(name for name in _TASK_BUNDLES if name not in aliases)


def register_mission(name: str, task: BaseTask, grader: Callable) -> None:
    """
    Add a mission. grader(trajectory) returns a score from records
    {"step", "state", "action"}. The score never replaces verified recovery.
    """
    key = name.strip().lower()
    if key == task.name:
        raise ValueError("the mission's short name and task.name must differ")
    bundle = TaskBundle(task=task, grader=grader)
    if _TASK_BUNDLES.get(key, bundle) != bundle:
        raise ValueError(f"Mission {name!r} is already registered")
    _TASK_BUNDLES[key] = bundle


def resolve_task_bundle(name: str) -> TaskBundle:
    """Resolve a task name to its task/grader pair."""
    key = name.strip().lower()
    if key not in _TASK_BUNDLES:
        raise KeyError(f"Unknown STRATOS task: {name}")
    return _TASK_BUNDLES[key]


def get_task(name: str) -> BaseTask:
    return resolve_task_bundle(name).task


def get_grader(name: str):
    return resolve_task_bundle(name).grader


def list_registered_tasks() -> Tuple[str, ...]:
    """Return canonical long-form task names for display or configuration."""
    return (
        EASY_TASK.name,
        MEDIUM_TASK.name,
        HARD_TASK.name,
    )


