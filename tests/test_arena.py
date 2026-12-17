"""The harness lift and the model-versus-harness crossover, asserted against planted truth."""

from __future__ import annotations

from src.config import SETTINGS
from src.evaluation.arena import default_seeds, evaluate, run_arena, standard_configs
from src.evaluation.comparison import crossover
from src.tasks.suite import build_suite, plans


def test_naive_solves_a_minority_and_full_solves_most():
    tasks = build_suite()
    plan_book = plans(tasks)
    seeds = default_seeds()
    naive, full = standard_configs()[0], standard_configs()[-1]
    mid = SETTINGS.stub.competence_mid
    naive_rate = evaluate(naive, mid, tasks, plan_book, seeds).success_rate
    full_rate = evaluate(full, mid, tasks, plan_book, seeds).success_rate
    assert naive_rate < 0.45
    assert full_rate > 0.80
    assert full_rate - naive_rate > 0.30


def test_success_rate_climbs_as_layers_are_added():
    rates = [result.success_rate for result in run_arena()]
    assert rates == sorted(rates)
    assert all(later > earlier for earlier, later in zip(rates, rates[1:], strict=False))


def test_weak_model_in_full_harness_beats_strong_model_in_naive_harness():
    result = crossover()
    assert result.weak_full_wins
    assert result.weak_full > result.strong_naive + 0.10
