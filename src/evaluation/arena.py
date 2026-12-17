"""The arena: run the suite across harness configs and models, measuring success.

Hold the model fixed and turn harness layers on one at a time; the success rate climbs
from a minority of tasks to most of them. Everything is seeded, so the numbers reproduce
exactly and every lift can be asserted against the planted answers.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from src.config import REPO_ROOT, SETTINGS
from src.harness.loop import HarnessConfig, run_agent
from src.models.stub import StubModel, ToolStep
from src.tasks.check import grade
from src.tasks.suite import Task, build_suite, make_tools, plans
from src.tools.kvstore import KVStore

ARENA_OUTPUT = REPO_ROOT / "outputs" / "data" / "arena.json"


def default_seeds(trials: int | None = None) -> list[int]:
    """The fixed list of trial seeds the arena averages over."""

    count = trials if trials is not None else SETTINGS.trials_per_task
    return [SETTINGS.seed + offset for offset in range(count)]


def standard_configs() -> list[HarnessConfig]:
    """The build-up: a bare loop, then one layer added at a time, in order."""

    naive_steps = SETTINGS.harness.max_steps_naive
    full_steps = SETTINGS.harness.max_steps_full
    retries = SETTINGS.harness.max_retries
    return [
        HarnessConfig("naive", max_steps=naive_steps),
        HarnessConfig("+parse", repair=True, max_steps=naive_steps),
        HarnessConfig(
            "+verify+retry",
            repair=True,
            verify=True,
            retry=True,
            max_steps=full_steps,
            max_retries=retries,
        ),
        HarnessConfig(
            "full",
            repair=True,
            verify=True,
            retry=True,
            manage_context=True,
            loop_detection=True,
            max_steps=full_steps,
            max_retries=retries,
        ),
    ]


@dataclass
class ConfigResult:
    """Aggregate outcome of one (config, competence) over the whole suite and all trials."""

    config_name: str
    competence: float
    success_rate: float
    avg_steps: float
    avg_retries: float
    avg_peak_chars: float
    n_trials: int
    per_kind: dict[str, float] = field(default_factory=dict)


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate(
    config: HarnessConfig,
    competence: float,
    tasks: list[Task],
    plan_book: dict[str, list[ToolStep]],
    seeds: list[int],
) -> ConfigResult:
    """Measure one config at one competence over every task and trial seed."""

    tools = make_tools()
    kvstore = tools["kvstore"]
    assert isinstance(kvstore, KVStore)
    outcomes: list[float] = []
    steps: list[float] = []
    retries: list[float] = []
    peaks: list[float] = []
    by_kind: dict[str, list[float]] = {}

    for seed in seeds:
        model = StubModel(plan_book, competence, seed=seed)
        for task in tasks:
            if task.kv_seed:
                kvstore.reset(task.kv_seed)
            run = run_agent(task, model, tools, config)
            success = 1.0 if grade(task, run.final_answer) else 0.0
            outcomes.append(success)
            steps.append(run.steps)
            retries.append(run.retries_used)
            peaks.append(run.peak_chars)
            by_kind.setdefault(task.kind, []).append(success)

    return ConfigResult(
        config_name=config.name,
        competence=competence,
        success_rate=_mean(outcomes),
        avg_steps=_mean(steps),
        avg_retries=_mean(retries),
        avg_peak_chars=_mean(peaks),
        n_trials=len(outcomes),
        per_kind={kind: _mean(values) for kind, values in by_kind.items()},
    )


def run_arena(competence: float | None = None) -> list[ConfigResult]:
    """Run every standard config at one competence (default: the mid preset)."""

    tasks = build_suite()
    plan_book = plans(tasks)
    seeds = default_seeds()
    level = competence if competence is not None else SETTINGS.stub.competence_mid
    return [evaluate(config, level, tasks, plan_book, seeds) for config in standard_configs()]


def _print_table(results: list[ConfigResult]) -> None:
    print(f"{'config':<16}{'success':>9}{'steps':>8}{'retries':>9}{'peak_chars':>12}")
    print("-" * 54)
    for row in results:
        print(
            f"{row.config_name:<16}{row.success_rate:>9.1%}{row.avg_steps:>8.2f}"
            f"{row.avg_retries:>9.2f}{row.avg_peak_chars:>12.0f}"
        )


def main() -> None:
    """``make tasks`` entry point: run the arena on the stub and save a summary."""

    level = SETTINGS.stub.competence_mid
    results = run_arena(level)
    print(f"Arena on the stub model (competence={level}, {results[0].n_trials} trials/config):\n")
    _print_table(results)

    ARENA_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    ARENA_OUTPUT.write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    print(f"\nSaved {ARENA_OUTPUT.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
