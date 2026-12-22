"""The historical mission loop used by inference.py."""

import pytest

from stratos.evaluation import run_all_tasks, run_task_with_trajectory
from stratos.tasks import available_task_names


@pytest.mark.parametrize("name", available_task_names())
def test_a_mission_repeats(name):
    first, second = (run_task_with_trajectory(name, lambda prompt: "no_action", 3) for _ in range(2))
    assert 0 < first[0] < 1 and first[0] == second[0]
    assert first[1].rewards == second[1].rewards and first[1].step_count > 0


def test_all_missions_give_a_score():
    scores = run_all_tasks(lambda prompt: "diagnose", 3)
    assert len(scores) == len(available_task_names()) and all(0 < s < 1 for s in scores.values())
