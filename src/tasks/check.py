"""Mechanical graders: success is measured against the planted answer, never judged.

:func:`grade` is the arena's scorer. :func:`answer_is_reachable` is the mechanical
no-answer-leak check used by the test and by ``check_conventions.py``: it asserts a
task's answer cannot simply be read out of the corpus, the seeded store, or the plan.
"""

from __future__ import annotations

from src.config import SETTINGS
from src.tasks.suite import Task


def answers_match(got: str, expected: str, tolerance: float | None = None) -> bool:
    """True if ``got`` equals ``expected`` as text or as numbers within tolerance."""

    got, expected = got.strip(), expected.strip()
    if got == expected:
        return True
    try:
        gap = abs(float(got) - float(expected))
    except ValueError:
        return False
    tol = SETTINGS.harness.float_tolerance if tolerance is None else tolerance
    return gap <= tol


def grade(task: Task, answer: str | None) -> bool:
    """Grade an agent's final answer against the task's planted answer."""

    return answer is not None and answers_match(answer, task.answer)


def answer_is_reachable(task: Task, corpus: list[str]) -> bool:
    """True if the planted answer can be read directly from a tool (a leak)."""

    answer = task.answer.strip()
    if any(answer in document for document in corpus):
        return True
    if any(str(value).strip() == answer for value in task.kv_seed.values()):
        return True
    for step in task.plan:
        for value in step.args.values():
            if isinstance(value, str) and answer in value:
                return True
    return False
