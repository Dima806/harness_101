"""The planted-ground-truth task suite.

Each task carries the model's PLAN (which tools to call, in order) and its planted
ANSWER. The answer is not written by hand: the suite runs the plan through the real
tools once and keeps the result, so the plan is guaranteed to solve the task and the
answer is guaranteed to be a computed value, never a fact the agent could look up.

Four families, two lengths:
* ``arithmetic`` and ``units``   one authoritative tool call;
* ``corpus`` and ``kvstore``     a lookup, then a calculator call that computes the answer.

The last tool call is always the authoritative one whose result is the answer, which is
what the grounded verifier relies on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.models.stub import ToolStep, _fill_args
from src.tools.base import Tool
from src.tools.calculator import Calculator
from src.tools.corpus_search import CorpusSearch
from src.tools.kvstore import KVStore
from src.tools.units import Units


@dataclass(frozen=True)
class Task:
    """One task: a prompt, the plan that solves it, and the planted answer."""

    task_id: str
    kind: str
    prompt: str
    plan: list[ToolStep]
    answer: str = ""
    kv_seed: dict[str, object] = field(default_factory=dict)

    @property
    def n_tool_steps(self) -> int:
        return len(self.plan)


def make_tools() -> dict[str, Tool]:
    """Build the four tools. The kvstore is reseeded per task by the caller."""

    tools: list[Tool] = [Calculator(), Units(), CorpusSearch(), KVStore()]
    return {tool.name: tool for tool in tools}


def simulate(task: Task, tools: dict[str, Tool]) -> str:
    """Run a task's plan through the real tools and return the authoritative result."""

    if task.kv_seed:
        kvstore = tools["kvstore"]
        assert isinstance(kvstore, KVStore)
        kvstore.reset(task.kv_seed)
    observations: list[str] = []
    for step in task.plan:
        filled = _fill_args(step.args, observations)
        result = tools[step.tool].call(filled)
        if not result.ok:
            raise RuntimeError(f"plan for {task.task_id} failed at {step.tool}: {result.error}")
        observations.append(result.value)
    return observations[-1]


def _calc(expression: str) -> ToolStep:
    return ToolStep("calculator", {"expression": expression})


def _raw_specs() -> list[Task]:
    """Tasks without their answer filled in yet (filled by :func:`build_suite`)."""

    specs: list[Task] = []

    arithmetic = [
        ("arith_01", "Compute the value of 3 * 14 + 2.", "3 * 14 + 2"),
        ("arith_02", "Compute the value of 120 / 8.", "120 / 8"),
        ("arith_03", "Compute the value of 7 * 7 + 6.", "7 * 7 + 6"),
        ("arith_04", "Compute the value of (18 + 6) * 5.", "(18 + 6) * 5"),
        ("arith_05", "Compute the value of 100 - 37.", "100 - 37"),
        ("arith_06", "Compute the value of 9 * 9 - 4.", "9 * 9 - 4"),
    ]
    for task_id, prompt, expression in arithmetic:
        specs.append(Task(task_id, "arithmetic", prompt, [_calc(expression)]))

    units = [
        ("units_01", "Convert 37 degrees Celsius to Fahrenheit.", "c_to_f", 37.0),
        ("units_02", "Convert 100 degrees Celsius to Fahrenheit.", "c_to_f", 100.0),
        ("units_03", "Convert 100 kilometres to miles.", "km_to_mi", 100.0),
        ("units_04", "Convert 10 kilograms to pounds.", "kg_to_lb", 10.0),
        ("units_06", "Convert 212 degrees Fahrenheit to Celsius.", "f_to_c", 212.0),
    ]
    for task_id, prompt, op, value in units:
        step = ToolStep("units", {"op": op, "value": value})
        specs.append(Task(task_id, "units", prompt, [step]))
    specs.append(
        Task(
            "units_05",
            "units",
            "How many days are there from 2024-01-01 to 2024-03-01?",
            [
                ToolStep(
                    "units", {"op": "days_between", "date_a": "2024-01-01", "date_b": "2024-03-01"}
                )
            ],
        )
    )

    corpus = [
        (
            "corpus_01",
            "Find the year Zubrowka was first chartered, then report how many years before the 2046 bicentennial that was.",
            "Zubrowka chartered free city year almanac",
            "2046 - {n0}",
        ),
        (
            "corpus_02",
            "Find the year the Grand Library of Lutzk opened, then report how many years before the 2046 bicentennial that was.",
            "Grand Library Lutzk completed opened scholars",
            "2046 - {n0}",
        ),
        (
            "corpus_03",
            "Find the year the Trans-Alpine railway opened to passengers, then report how many years before the 2046 bicentennial that was.",
            "Trans-Alpine railway passes passengers opened",
            "2046 - {n0}",
        ),
        (
            "corpus_04",
            "Find the height of Mount Gabelmeister in metres, then report it rounded down to the nearest hundred metres.",
            "Mount Gabelmeister tallest peak height metres",
            "{n0} // 100 * 100",
        ),
        (
            "corpus_05",
            "Find the year the Confectioners' Fair in Nebelsbad began, then report how many years before the 2046 bicentennial that was.",
            "Confectioners Fair Nebelsbad bakers autumn",
            "2046 - {n0}",
        ),
        (
            "corpus_06",
            "Find the width of the great bridge near Ruritania in metres, then report it rounded down to the nearest hundred metres.",
            "great bridge river Ruritania width metres bank",
            "{n0} // 100 * 100",
        ),
    ]
    for task_id, prompt, query, expression in corpus:
        plan = [ToolStep("corpus_search", {"query": query}), _calc(expression)]
        specs.append(Task(task_id, "corpus", prompt, plan))

    kvstore = [
        (
            "kv_01",
            "The store holds a balance under key 'ledger_alpha'. Report the balance after a 15 unit fee is subtracted.",
            "ledger_alpha",
            340,
            "{n0} - 15",
        ),
        (
            "kv_02",
            "The store holds a sensor reading under key 'sensor_delta'. Report the reading doubled.",
            "sensor_delta",
            72,
            "{n0} * 2",
        ),
        (
            "kv_03",
            "The store holds a count under key 'vault_count'. Report the count plus 12.",
            "vault_count",
            88,
            "{n0} + 12",
        ),
        (
            "kv_04",
            "The store holds a meter reading under key 'meter_gamma'. Report the reading minus 90.",
            "meter_gamma",
            250,
            "{n0} - 90",
        ),
        (
            "kv_05",
            "The store holds a quantity under key 'crate_beta'. Report the quantity tripled.",
            "crate_beta",
            23,
            "{n0} * 3",
        ),
        (
            "kv_06",
            "The store holds a total under key 'tally_zeta'. Report the total halved.",
            "tally_zeta",
            400,
            "{n0} / 2",
        ),
    ]
    for task_id, prompt, key, seed_value, expression in kvstore:
        plan = [ToolStep("kvstore", {"op": "get", "key": key}), _calc(expression)]
        specs.append(Task(task_id, "kvstore", prompt, plan, kv_seed={key: seed_value}))

    return specs


def build_suite() -> list[Task]:
    """Return the full task suite with every planted answer computed from its plan."""

    tools = make_tools()
    tasks: list[Task] = []
    for spec in _raw_specs():
        answer = simulate(spec, tools)
        tasks.append(Task(spec.task_id, spec.kind, spec.prompt, spec.plan, answer, spec.kv_seed))
    return tasks


def plans(tasks: list[Task]) -> dict[str, list[ToolStep]]:
    """The plan book the stub model is driven by (its competence, not its answers)."""

    return {task.task_id: task.plan for task in tasks}
