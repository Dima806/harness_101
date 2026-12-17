"""The loop halts, respects the step budget, and always resolves to an answer or a give-up."""

from __future__ import annotations

from src.evaluation.arena import standard_configs
from src.harness.loop import HarnessConfig, run_agent
from src.models.stub import StubModel
from src.tasks.check import grade
from src.tasks.suite import build_suite, make_tools, plans

TERMINAL = {
    "final",
    "withheld",
    "parse_error",
    "tool_error",
    "unknown_tool",
    "budget",
    "loop_detected",
}


def test_competent_model_solves_every_task_and_emits_a_final_answer():
    tasks = build_suite()
    model = StubModel(plans(tasks), competence=1.0, seed=7)
    tools = make_tools()
    full = standard_configs()[-1]
    for task in tasks:
        if task.kv_seed:
            tools["kvstore"].reset(task.kv_seed)
        run = run_agent(task, model, tools, full)
        assert run.stop_reason == "final"
        assert run.final_answer == task.answer
        assert grade(task, run.final_answer)
        assert run.steps <= full.max_steps


def test_loop_always_halts_within_budget_even_when_stuck():
    tasks = build_suite()
    # Competence 0 and no repair: the model never makes progress, so the loop must still
    # halt at the budget and resolve to an explicit give-up, never hang.
    model = StubModel(plans(tasks), competence=0.0, seed=1)
    tools = make_tools()
    stuck = HarnessConfig(
        "stuck", repair=False, verify=True, retry=True, max_steps=5, max_retries=50
    )
    run = run_agent(tasks[0], model, tools, stuck)
    assert run.steps <= 5
    assert run.stop_reason in TERMINAL
    assert run.final_answer is None or isinstance(run.final_answer, str)


def test_budget_bounds_the_step_count_for_every_config():
    tasks = build_suite()
    model = StubModel(plans(tasks), competence=0.3, seed=3)
    tools = make_tools()
    for config in standard_configs():
        run = run_agent(tasks[12], model, tools, config)  # a two-step corpus task
        assert run.steps <= config.max_steps
