"""The experiment that settles it: a weak model in the full harness versus a strong
model in the naive harness.

Reuses the arena's :func:`evaluate`. Provides a competence sweep (for the crossover plot)
and a single crossover verdict (asserted in the tests and shown in the showpiece notebook).
"""

from __future__ import annotations

from dataclasses import dataclass

from src.config import SETTINGS
from src.evaluation.arena import default_seeds, evaluate, standard_configs
from src.harness.loop import HarnessConfig
from src.models.stub import ToolStep
from src.tasks.suite import Task, build_suite, plans


def naive_config() -> HarnessConfig:
    return standard_configs()[0]


def full_config() -> HarnessConfig:
    return standard_configs()[-1]


@dataclass
class SweepPoint:
    """Success of the naive and full harness at one competence level."""

    competence: float
    naive: float
    full: float


def competence_sweep(
    levels: list[float],
    tasks: list[Task] | None = None,
    plan_book: dict[str, list[ToolStep]] | None = None,
    seeds: list[int] | None = None,
) -> list[SweepPoint]:
    """Success of naive vs full across competence levels (for the crossover plot)."""

    tasks = tasks if tasks is not None else build_suite()
    plan_book = plan_book if plan_book is not None else plans(tasks)
    seeds = seeds if seeds is not None else default_seeds()
    naive, full = naive_config(), full_config()
    points = []
    for level in levels:
        naive_rate = evaluate(naive, level, tasks, plan_book, seeds).success_rate
        full_rate = evaluate(full, level, tasks, plan_book, seeds).success_rate
        points.append(SweepPoint(level, naive_rate, full_rate))
    return points


@dataclass
class Crossover:
    """A strong model in the naive harness versus a weak model in the full harness."""

    strong_competence: float
    weak_competence: float
    strong_naive: float
    weak_full: float

    @property
    def weak_full_wins(self) -> bool:
        return self.weak_full > self.strong_naive


def crossover(
    tasks: list[Task] | None = None,
    plan_book: dict[str, list[ToolStep]] | None = None,
    seeds: list[int] | None = None,
) -> Crossover:
    """Measure the weak+full vs strong+naive crossover against the planted answers."""

    tasks = tasks if tasks is not None else build_suite()
    plan_book = plan_book if plan_book is not None else plans(tasks)
    seeds = seeds if seeds is not None else default_seeds()
    strong = SETTINGS.stub.competence_strong
    weak = SETTINGS.stub.competence_weak
    strong_naive = evaluate(naive_config(), strong, tasks, plan_book, seeds).success_rate
    weak_full = evaluate(full_config(), weak, tasks, plan_book, seeds).success_rate
    return Crossover(strong, weak, strong_naive, weak_full)
