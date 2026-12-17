"""Task ground truth is not reachable by the model or the tools."""

from __future__ import annotations

from src.tasks.check import answer_is_reachable
from src.tasks.suite import build_suite
from src.tools.corpus_search import CorpusSearch, load_corpus


def test_no_task_answer_is_reachable_from_a_tool():
    corpus = load_corpus()
    for task in build_suite():
        assert not answer_is_reachable(task, corpus), f"{task.task_id} leaks its answer"


def test_corpus_search_never_returns_a_task_answer_verbatim():
    search = CorpusSearch()
    for task in build_suite():
        for step in task.plan:
            if step.tool == "corpus_search":
                hit = search.call(step.args)
                assert task.answer not in hit.value


def test_the_stub_plan_never_contains_the_answer_literal():
    # The model is driven by the plan (which tools to call), never by the answer. The
    # answer must only emerge from executing a real tool.
    for task in build_suite():
        for step in task.plan:
            for value in step.args.values():
                assert task.answer not in str(value)
